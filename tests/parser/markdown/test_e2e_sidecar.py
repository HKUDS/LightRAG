"""End-to-end: markdown → IRDoc → sidecar files, and re-parse stability.

Drives the parser's ``extract`` + ``build_ir`` hooks through the real
``write_sidecar`` (the same path ``NativeParserBase.parse`` uses) and asserts
the produced sidecar shape, then re-runs to confirm byte-stable content blocks
(no runtime stamping leaks into the per-block content).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import lightrag.parser.markdown.parser as md_parser
from lightrag.chunk_schema import strip_internal_multimodal_markup_for_extraction
from lightrag.chunker.paragraph_semantic import chunking_by_paragraph_semantic
from lightrag.parser.base import ParseContext
from lightrag.parser.markdown.parser import NativeMarkdownParser
from lightrag.sidecar import write_sidecar
from lightrag.table_markup import TABLE_TAG_RE
from lightrag.utils import Tokenizer, TokenizerInterface
from lightrag.utils_pipeline import compute_text_content_hash, make_lightrag_doc_content


pytestmark = pytest.mark.offline

_MD = """# Doc Title{before_image}![ Fig. 1: R\\_1 &lt; "A" ](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==)

## <mddrawing ref="d1"/> Press # ![key](key.png)

| Name | Age |
|------|-----|
| Bob  | 30  |

$$
E = mc^2
$$

<table><thead><tr><th>K</th></tr></thead><tbody><tr><td>a</td></tr></tbody></table>
"""


def _build_sidecar(tmp_path: Path, md_text: str) -> Path:
    parser = NativeMarkdownParser()
    parsed_dir = tmp_path / "doc.md.parsed"
    asset_dir = parsed_dir / "doc.blocks.assets"
    parsed_dir.mkdir(parents=True)
    asset_dir.mkdir()
    blocks, _, meta = parser._extract_text(md_text, bundle_root=None)
    ir = parser.build_ir(
        blocks,
        document_name="doc.md",
        asset_dir_name=asset_dir.name,
        metadata=meta,
    )
    write_sidecar(
        ir,
        parsed_dir=parsed_dir,
        doc_id="doc-test",
        engine="native",
        clean_parsed_dir=False,
        block_drawing_path_style=parser.sidecar_path_style,
    )
    return parsed_dir


def _content_lines(parsed_dir: Path) -> list[str]:
    lines = (parsed_dir / "doc.blocks.jsonl").read_text().splitlines()
    return [line for line in lines if json.loads(line).get("type") == "content"]


@pytest.mark.parametrize(
    "before_image", [" ##\n\nIntro ", " "], ids=["body", "heading"]
)
def test_sidecar_files_and_payload(tmp_path: Path, before_image: str):
    parsed_dir = _build_sidecar(tmp_path, _MD.format(before_image=before_image))
    assert (parsed_dir / "doc.blocks.jsonl").is_file()
    assert (parsed_dir / "doc.tables.json").is_file()
    assert (parsed_dir / "doc.equations.json").is_file()
    assert (parsed_dir / "doc.drawings.json").is_file()
    assets = list((parsed_dir / "doc.blocks.assets").iterdir())
    assert len(assets) == 1 and assets[0].read_bytes().startswith(b"\x89PNG")

    blocks = (parsed_dir / "doc.blocks.jsonl").read_text()
    assert "base64" not in blocks
    meta_line, title, section = map(json.loads, blocks.splitlines())
    assert meta_line["document_format"] == "md"
    assert meta_line["doc_title"] == "Doc Title"
    assert meta_line["parse_engine"] == "native"
    assert title["heading"] == "Doc Title"
    assert title["positions"][0]["anchor"] == "Doc Title"
    # Skipping the relative image must not turn the literal # into closing
    # syntax, and an author-written marker example stays in the heading.
    assert section["heading"] == '<mddrawing ref="d1"/> Press #'
    assert section["parent_headings"] == ["Doc Title"]
    assert title["content"].startswith(f"# Doc Title{before_image}<drawing ")

    tables = json.loads((parsed_dir / "doc.tables.json").read_text())["tables"]
    fmts = sorted(t["format"] for t in tables.values())
    assert fmts == ["html", "json"]
    # Pipe-table header survives as a JSON grid; HTML header as a <thead>.
    json_table = next(t for t in tables.values() if t["format"] == "json")
    assert json.loads(json_table["table_header"]) == [["Name", "Age"]]
    html_table = next(t for t in tables.values() if t["format"] == "html")
    assert "<thead>" in html_table["table_header"]

    equations = json.loads((parsed_dir / "doc.equations.json").read_text())["equations"]
    assert any(e["content"] == "E = mc^2" for e in equations.values())

    drawings = json.loads((parsed_dir / "doc.drawings.json").read_text())["drawings"]
    (drawing,) = drawings.values()
    assert drawing["path"].startswith("doc.blocks.assets/")
    assert drawing["format"] == "png"
    # The alt text is the caption: decoded in the sidecar, escaped in the tag.
    assert drawing["caption"] == 'Fig. 1: R_1 < "A"'
    assert 'caption="Fig. 1: R_1 &lt; &quot;A&quot;"' in title["content"]


class _CharTokenizer(TokenizerInterface):
    """Keep chunk boundaries deterministic without downloading tokenizer data."""

    def encode(self, content: str) -> list[int]:
        return [ord(c) for c in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


@pytest.mark.offline
@pytest.mark.parametrize(
    "row_count", [0, 2, 40], ids=["header-only", "unsplit", "split"]
)
def test_pipe_table_headers_survive_paragraph_chunking(tmp_path: Path, row_count: int):
    header = ["Component", "Limit"]
    rows = [[f"Widget_{i:02d}", str(1000 + i)] for i in range(row_count)]
    markdown = "| Component | Limit |\n| --- | --- |\n" + "".join(
        f"| {name} | {limit} |\n" for name, limit in rows
    )
    parsed_dir = _build_sidecar(tmp_path, markdown)
    content = "\n\n".join(
        json.loads(line)["content"] for line in _content_lines(parsed_dir)
    )
    tokenizer = Tokenizer(model_name="char", tokenizer=_CharTokenizer())
    chunk_size = 512
    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        content,
        chunk_size,
        chunk_overlap_token_size=0,
        blocks_path=str(parsed_dir / "doc.blocks.jsonl"),
        doc_id="doc-test",
    )

    assert len(chunks) > 1 if row_count == 40 else len(chunks) == 1
    recovered_rows = []
    for chunk in chunks:
        assert len(tokenizer.encode(chunk["content"])) <= chunk_size
        chunk_tables = list(TABLE_TAG_RE.finditer(chunk["content"]))
        assert chunk_tables, "Each table chunk must retain its table markup"
        for table in chunk_tables:
            chunk_rows = json.loads(table.group("body"))
            assert chunk_rows[0] == header
            assert chunk_rows.count(header) == 1
            recovered_rows.extend(chunk_rows[1:])
    assert recovered_rows == rows

    (table_entry,) = json.loads((parsed_dir / "doc.tables.json").read_text())[
        "tables"
    ].values()
    assert json.loads(table_entry["content"]) == [header, *rows]
    assert json.loads(table_entry["table_header"]) == [header]
    assert table_entry["dimension"] == [row_count + 1, 2]


@pytest.mark.offline
@pytest.mark.parametrize("row_count", [2, 40], ids=["unsplit", "split"])
def test_pipe_table_cell_holding_closing_table_tag_survives_chunking(
    tmp_path: Path, row_count: int
):
    """A cell whose text is ``</table>`` must not end the table tag early —
    in the block the writer emits, in the slices the chunker re-serializes, or
    in the header it re-injects into them."""
    header = ["Tag", "</table>"]
    rows = [[f"Widget_{i:02d}", str(1000 + i)] for i in range(row_count)]
    rows.insert(row_count // 2, ["</table>", "closes an HTML table"])
    markdown = "| Tag | </table> |\n| --- | --- |\n" + "".join(
        f"| {name} | {meaning} |\n" for name, meaning in rows
    )
    parsed_dir = _build_sidecar(tmp_path, markdown + "\nAfter the table.\n")
    blocks = [json.loads(line)["content"] for line in _content_lines(parsed_dir)]
    block_tables = [m for b in blocks for m in TABLE_TAG_RE.finditer(b)]
    assert len(block_tables) == 1
    assert json.loads(block_tables[0].group("body")) == [header, *rows]

    tokenizer = Tokenizer(model_name="char", tokenizer=_CharTokenizer())
    chunk_size = 512
    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        "\n\n".join(blocks),
        chunk_size,
        chunk_overlap_token_size=0,
        blocks_path=str(parsed_dir / "doc.blocks.jsonl"),
        doc_id="doc-test",
    )

    assert len(chunks) > 1 if row_count == 40 else len(chunks) == 1
    recovered_rows = []
    for chunk in chunks:
        assert len(tokenizer.encode(chunk["content"])) <= chunk_size
        # What the extraction prompt receives still holds whole tables only.
        for text in (
            chunk["content"],
            strip_internal_multimodal_markup_for_extraction(chunk["content"]),
        ):
            tables = list(TABLE_TAG_RE.finditer(text))
            assert len(tables) == text.count("</table>") == 1, text
            assert json.loads(tables[0].group("body"))[0] == header
        recovered_rows.extend(json.loads(tables[0].group("body"))[1:])
    assert recovered_rows == rows

    (table_entry,) = json.loads((parsed_dir / "doc.tables.json").read_text())[
        "tables"
    ].values()
    assert table_entry["format"] == "json"
    assert json.loads(table_entry["content"]) == [header, *rows]


@pytest.mark.offline
@pytest.mark.parametrize("wrapper", ["{}", "`{}`", "```xml\n{}\n```"])
@pytest.mark.parametrize("literals_first", [True, False])
def test_source_marker_literals_survive_real_multimodal_items(
    tmp_path: Path, wrapper: str, literals_first: bool
):
    literals = (
        '<mdtable ref="t1"/> <mdequation ref="e1"/> <mddrawing ref="d1"/>\n'
        "{{TBL:tb1}} {{EQ:eq2}} {{IMG:im3}} {{EQI:eq2}}\n"
        "{{TBL:unknown}} {{IMG:unknown}} {{EQ:unknown}} {{EQI:unknown}}"
    )
    literal_block = wrapper.format(literals)
    actual = (
        "| Column |\n| --- |\n| Actual table |\n\n$$ x^2 $$\n\n"
        "![image](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==)"
    )
    sections = ["# Literals\n\n" + literal_block, "# Actual\n\n" + actual]
    if not literals_first:
        sections.reverse()
    markdown = "\n\n".join(sections)
    parsed = _build_sidecar(tmp_path / "first", markdown)
    content = "\n\n".join(
        json.loads(line)["content"] for line in _content_lines(parsed)
    )
    assert literal_block in content
    assert content.count("Actual table") == 1
    for plural, tag in [
        ("tables", "table"),
        ("equations", "equation"),
        ("drawings", "drawing"),
    ]:
        entries = json.loads((parsed / f"doc.{plural}.json").read_text())[plural]
        assert len(entries) == 1
        assert content.count(f'<{tag} id="') == 1
    assert _content_lines(parsed) == _content_lines(
        _build_sidecar(tmp_path / "second", markdown)
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_parser_persists_literal_examples_verbatim(tmp_path: Path):
    source = tmp_path / "literal.md"
    literal = (
        '```text\n<mdtable ref="t1"/> <mdequation ref="e1"/>\n'
        "{{TBL:tb1}} {{IMG:unknown}} {{EQ:eq2}} {{EQI:unknown}}\n```"
    )
    source.write_text(
        "# Literal\n\n"
        + literal
        + "\n\n| Column |\n| --- |\n| Actual |\n\n$$ x^2 $$\n",
        encoding="utf-8",
    )

    class Rag:
        saved = None

        def _resolve_source_file_for_parser(self, file_path, **kwargs):
            return str(source)

        async def _persist_parsed_full_docs(self, doc_id, data):
            self.saved = data

    rag = Rag()
    result = await NativeMarkdownParser().parse(
        ParseContext(rag, "doc-literal", source.name, {"parse_engine": "native"})
    )
    assert literal in result.content
    assert result.content.count("Actual") == 1
    assert rag.saved["content"] == make_lightrag_doc_content(result.content)
    rows = [
        json.loads(line) for line in Path(result.blocks_path).read_text().splitlines()
    ]
    assert any(literal in row.get("content", "") for row in rows)


_MD_EXTERNAL = """# T

See ![Chart of recall](http://host/y.png) inline.
"""


def test_external_image_download_failure_renders_empty_path_with_src(
    tmp_path: Path, monkeypatch
):
    # A failed download falls back to an external-link drawing: nothing is
    # materialized, so ``path`` renders empty and the URL survives only in
    # ``src`` — never duplicated into ``path``.
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "true")
    monkeypatch.delenv("NATIVE_MD_IMAGE_DOWNLOAD_REQUIRED", raising=False)

    def _refuse(self, src):
        raise ValueError("download refused (test)")

    monkeypatch.setattr(md_parser._MarkdownImageResolver, "_download", _refuse)

    parsed_dir = _build_sidecar(tmp_path / "a", _MD_EXTERNAL)

    (tag_content,) = [
        json.loads(line)["content"]
        for line in _content_lines(parsed_dir)
        if "<drawing" in line
    ]
    assert 'path="" src="http://host/y.png"' in tag_content
    # Nothing materialized: the writer leaves no asset files behind (it
    # removes the pre-created empty assets dir entirely).
    asset_dir = parsed_dir / "doc.blocks.assets"
    assert not asset_dir.exists() or list(asset_dir.iterdir()) == []

    drawings = json.loads((parsed_dir / "doc.drawings.json").read_text())["drawings"]
    (drawing,) = drawings.values()
    assert drawing["path"] == ""
    assert drawing["src"] == "http://host/y.png"
    assert drawing["format"] == "png"
    # The caption is all that is left of the image for entity extraction.
    assert drawing["caption"] == "Chart of recall"
    assert strip_internal_multimodal_markup_for_extraction(tag_content).endswith(
        'See <drawing caption="Chart of recall" /> inline.'
    )

    # Identity anchoring: the new rendering is deterministic — blockids and
    # the dedup content hash reproduce across rebuilds (the migration off
    # the old path==src representation is a one-time, controlled shift).
    second_dir = _build_sidecar(tmp_path / "b", _MD_EXTERNAL)
    first_lines = _content_lines(parsed_dir)
    second_lines = _content_lines(second_dir)
    assert first_lines == second_lines
    assert [json.loads(line)["blockid"] for line in first_lines] == [
        json.loads(line)["blockid"] for line in second_lines
    ]
    merged = "\n\n".join(json.loads(line)["content"] for line in first_lines)
    merged_second = "\n\n".join(json.loads(line)["content"] for line in second_lines)
    assert compute_text_content_hash(merged) == compute_text_content_hash(merged_second)
