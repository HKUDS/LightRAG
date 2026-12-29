"""MinerU IR builder: ``content_list.json`` (+ images/) → :class:`IRDoc`.

Input contract: a ``*.mineru_raw/`` directory containing at least
``content_list.json``. Optional sibling resources (``images/``,
``middle.json``, ``full.md``, ``layout.pdf``) are kept as-is; this builder
only reads the content list and image asset bytes.

Conversion rules (informed by spec §3-§六):

- ``text`` items with ``text_level>0`` and ``title`` / ``section_header``
  start a NEW block. The heading text is rendered with a markdown ``#``
  prefix matching the level (``# foo``, ``## bar`` …) as the first line of
  the new block's content.
- All other items (``text``, ``list``, ``code``, ``table``, ``image``,
  ``equation``) are MERGED into the current block — their text / placeholder
  is appended (newline-separated) to the heading's block. This mirrors the
  native docx parser's "split-by-heading, merge-everything-under-heading"
  behavior (see ``parser/docx/parse_document.py``).
- Content emitted before the first heading lands in a synthetic
  ``Preface/Uncategorized`` block at level 0.
- ``list`` items joined with ``\n``; ``code`` body taken from ``code_body``
  if present, with ``code_caption`` lines before it and ``code_footnote``
  lines after it.
- ``table`` → IRTable + ``{{TBL:k}}`` placeholder. MinerU HTML tables are
  preserved verbatim on ``IRTable.html`` so merged cells (``rowspan`` /
  ``colspan``) survive in ``tables.json``; the block placeholder receives
  only the table's inner HTML to avoid nested ``<table>`` wrappers. ``rows``
  is reserved for explicit 2D-array / non-HTML compatibility inputs. A real
  HTML ``<thead>`` populates ``table_header`` (per spec §5); otherwise the
  adapter does not guess a header row.
- ``image`` / ``picture`` / ``drawing`` / ``chart`` → IRDrawing + ``{{IMG:k}}``
  placeholder. Asset bytes are referenced via ``img_path`` relative to the raw
  dir. ``chart`` items (MinerU >= 3.x) carry their text in ``chart_caption`` /
  ``chart_footnote`` instead of ``image_caption`` / ``image_footnote``. The
  item's text payload (``_coerce_text``: the first non-empty STRING among
  ``text`` / ``content`` / ``body`` / ``code_body`` — MinerU's recognised
  picture body, often empty but populated e.g. with a chart's data table) is
  appended after the placeholder. When image analysis runs, that recognised
  text and the VLM's own description of the same picture both end up in the
  body; upstream's markdown does the same (image + chart content block).
- ``equation`` → IREquation. ``is_block`` is decided by whether
  ``text_format=="block"`` (MinerU explicit flag) OR ``text_level==0`` with
  no inline neighbours; otherwise inline. The latex string is preserved
  verbatim (including any ``$$``/``$`` wrappers) so ``blocks.jsonl``'s
  ``<equation>`` body matches MinerU's raw output; the writer strips the
  wrappers when persisting ``equations.json`` content.
- ``page_idx`` + ``bbox`` → ``IRPosition(type="bbox", anchor=page, range=[x0,y0,x1,y1])``.
  Empty/missing bbox is acceptable; positions accumulate on the merged block.
- ``IRDoc.split_option`` records the MinerU engine version when available.
- ``IRDoc.bbox_attributes`` defaults to ``{"origin":"LEFTTOP","max":1000}``
  reflecting MinerU's PDF coordinate convention. Operators may override
  via ``MINERU_BBOX_ATTRIBUTES`` (JSON string).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from lightrag.parser._html_table import (
    HTMLTableInfo,
    extract_html_table_info,
    extract_thead_html,
    html_table_inner_body,
    looks_like_html_table_payload,
    unwrap_html_table,
)
from lightrag.parser._markdown import (
    render_heading_line,
    strip_heading_markdown_prefix,
)
from lightrag.sidecar.ir import (
    AssetSpec,
    IRBlock,
    IRDoc,
    IRDrawing,
    IREquation,
    IRPosition,
    IRTable,
)
from lightrag.sidecar.placeholders import PLACEHOLDER_TOKEN_RE
from lightrag.utils import logger


PREFACE_HEADING = "Preface/Uncategorized"
CONTENT_LIST_FILENAME = "content_list.json"

# MinerU item types whose payload IS plain text: an empty one is layout noise
# (a blank running head, a heading the model could not read), not information
# the builder failed to map. Everything else that reaches the text fallback
# without usable text is a structural item — a picture-like type or a payload
# shape the dispatch does not know yet — so it gets a debug breadcrumb and is
# counted into the end-of-parse WARNING summary.
# ``text`` / ``list`` / ``code`` / ``equation`` / ``table`` / the drawing types
# and ``page_number`` never reach the fallback: they have their own branch.
_KNOWN_EMPTY_TYPES = frozenset(
    {
        "title",
        "section_header",
        "header",
        "footer",
        "ref_text",
        "aside_text",
        "page_footnote",
        "phonetic",
        "discarded",
    }
)


class MinerUIRBuilder:
    """Stateless except for env-driven config. Reusable across calls."""

    def __init__(self) -> None:
        self.engine_version = os.getenv("MINERU_ENGINE_VERSION", "").strip()
        # Mirror MinerURawClient.__init__: when this is set, the downloader
        # stores ALL referenced images (including relative ones) under
        # ``images/<basename>``. The builder has to look in the same place.
        self.image_url_template = os.getenv("MINERU_IMAGE_URL_TEMPLATE", "").strip()
        self.bbox_attributes = self._load_bbox_attributes_env()

    def _load_bbox_attributes_env(self) -> dict[str, Any]:
        default = {"origin": "LEFTTOP", "max": 1000}
        raw = os.getenv("MINERU_BBOX_ATTRIBUTES", "").strip()
        if not raw:
            return default
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning(
                "[mineru_ir_builder] MINERU_BBOX_ATTRIBUTES is not valid JSON "
                "(%s); falling back to default %s",
                exc,
                default,
            )
            return default
        if not isinstance(parsed, dict):
            logger.warning(
                "[mineru_ir_builder] MINERU_BBOX_ATTRIBUTES must decode to a JSON "
                "object, got %s; falling back to default %s",
                type(parsed).__name__,
                default,
            )
            return default
        return parsed

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def normalize_from_workdir(
        self,
        raw_dir: Path,
        *,
        document_name: str,
    ) -> IRDoc:
        """Read ``raw_dir/content_list.json`` and emit an IRDoc.

        ``document_name`` is the canonical filename (e.g. ``foo.pdf``) used
        for ``meta.document_name``; resolved by the caller from the parser
        hint chain.
        """
        content_list_path = raw_dir / "content_list.json"
        if not content_list_path.is_file():
            raise FileNotFoundError(
                f"MinerU raw bundle missing content_list.json at {raw_dir}"
            )
        content_list = json.loads(content_list_path.read_text(encoding="utf-8"))
        if not isinstance(content_list, list):
            raise ValueError(
                f"MinerU content_list.json malformed (not a JSON array) at {raw_dir}"
            )
        return self._normalize_content_list(
            content_list, raw_dir, document_name=document_name
        )

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def _normalize_content_list(
        self,
        content_list: list[Any],
        raw_dir: Path,
        *,
        document_name: str,
    ) -> IRDoc:
        document_format = Path(document_name).suffix.lower().lstrip(".")

        blocks: list[IRBlock] = []
        assets: list[AssetSpec] = []
        seen_assets: dict[str, str] = {}  # ref → suggested_name
        doc_title = ""

        # Reserve literal keys before allocating any placeholders. Besides
        # ordinary text, lists, code and the captions of empty tables can
        # contribute source text to a block after the payload it describes.
        source_keys = {
            match.group(2)
            for item in content_list
            if isinstance(item, dict)
            for text in (
                _coerce_text(item),
                *_as_str_list(item.get("list_items")),
                *_as_str_list(item.get("code_caption")),
                *_as_str_list(item.get("code_body")),
                *_as_str_list(item.get("code_footnote")),
                *_as_str_list(item.get("caption") or item.get("table_caption")),
                *_as_str_list(item.get("table_footnote") or item.get("footnotes")),
            )
            for match in PLACEHOLDER_TOKEN_RE.finditer(text)
        }
        placeholder_counter = 0

        def _next_key(prefix: str) -> str:
            nonlocal placeholder_counter
            while True:
                placeholder_counter += 1
                key = f"{prefix}{placeholder_counter}"
                if key not in source_keys:
                    return key

        # Heading hierarchy stack of (level, heading) with strictly increasing
        # levels, so it holds only true ancestors even when levels skip or
        # the document starts below level 1.
        heading_stack: list[tuple[int, str]] = []

        # Current-block accumulator. The block is materialized when the next
        # heading arrives (or at end-of-document). The initial block is the
        # synthetic "Preface/Uncategorized" container at level 0.
        cb_lines: list[str] = []
        cb_tables: list[IRTable] = []
        cb_drawings: list[IRDrawing] = []
        cb_equations: list[IREquation] = []
        # Positions are split into two channels:
        # - ``cb_page_set`` collects ``page_idx`` of bbox-less items; at flush
        #   each unique page becomes one anchor-only summary ``IRPosition``.
        # - ``cb_bbox_positions`` keeps one fine-grained position per item that
        #   carried a parseable bbox (anchor + range), in source order, with
        #   no deduplication.
        cb_page_set: set[str] = set()
        cb_bbox_positions: list[IRPosition] = []
        cb_heading = PREFACE_HEADING
        cb_level = 0
        cb_parents: list[str] = []

        def _record_position(item: dict) -> None:
            """Route an item's positional info into the right channel.

            Items with a parseable ``bbox`` produce one fine-grained
            IRPosition appended to ``cb_bbox_positions`` (no dedupe).
            Otherwise, ``page_idx`` (if any) is added to ``cb_page_set``
            and emitted as a single anchor-only summary entry at flush.
            """
            bbox_pos = _extract_bbox_position(item)
            if bbox_pos is not None:
                cb_bbox_positions.append(bbox_pos)
                return
            page = _extract_page_anchor(item)
            if page is not None:
                cb_page_set.add(page)

        def _flush_block() -> None:
            """Emit the in-flight block if it carries any content."""
            nonlocal cb_lines, cb_tables, cb_drawings, cb_equations
            nonlocal cb_page_set, cb_bbox_positions
            has_payload = bool(cb_lines or cb_tables or cb_drawings or cb_equations)
            if not has_payload:
                return
            content = "\n".join(line for line in cb_lines if line)
            if not content.strip() and not (cb_tables or cb_drawings or cb_equations):
                # Reset and skip — nothing meaningful to emit.
                cb_lines = []
                cb_page_set = set()
                cb_bbox_positions = []
                return
            positions = [
                IRPosition(type="bbox", anchor=p)
                for p in _sort_page_anchors(cb_page_set)
            ] + list(cb_bbox_positions)
            blocks.append(
                IRBlock(
                    content_template=content,
                    heading=cb_heading,
                    level=cb_level,
                    parent_headings=list(cb_parents),
                    positions=positions,
                    tables=list(cb_tables),
                    drawings=list(cb_drawings),
                    equations=list(cb_equations),
                )
            )
            cb_lines = []
            cb_tables = []
            cb_drawings = []
            cb_equations = []
            cb_page_set = set()
            cb_bbox_positions = []

        def _open_block(
            heading: str, level: int, parents: list[str], raw_heading: str | None = None
        ) -> None:
            nonlocal cb_heading, cb_level, cb_parents
            cb_heading = heading
            cb_level = level
            cb_parents = parents
            # Render the heading line into the block body so the merged
            # text reads like markdown (``# Foo`` / ``## Bar`` / …). Levels
            # are capped at 6 ``#`` and headings already carrying a markdown
            # prefix are left untouched (see ``render_heading_line``).
            cb_lines.append(render_heading_line(level, raw_heading or heading))

        def _append_text(text: str) -> bool:
            """Append ``text`` to the current block body and return whether
            anything was actually written. Callers use the return value to
            decide whether to also record the item's source position — an
            empty text item must NOT leak its ``page_idx`` to the block.
            """
            if not text:
                return False
            cb_lines.append(text)
            return True

        # Types whose items reached the text fallback with nothing usable,
        # counted for the end-of-parse summary below.
        dropped_by_type: dict[str, int] = {}

        for item_index, item in enumerate(content_list):
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or item.get("label") or "").lower()

            # Page numbers are layout noise, not document body. MinerU emits a
            # ``page_number`` item per page; skip it entirely so it never enters
            # the block content nor leaks its page_idx into block positions.
            # (Empty-text page numbers were already dropped by the fallback's
            # _append_text guard; this also drops page numbers that carry real
            # text like "12" / "iii".)
            if item_type == "page_number":
                continue

            heading_text, heading_level = _detect_heading(item, item_type)
            if heading_text:
                clean_heading = strip_heading_markdown_prefix(heading_text)
                # Heading hierarchy is updated unconditionally so deeper
                # parents resolve correctly once the next real body item
                # opens a fresh block.
                while heading_stack and heading_stack[-1][0] >= heading_level:
                    heading_stack.pop()
                parents = [h for _, h in heading_stack if h]
                heading_stack.append((heading_level, clean_heading))

                # Every recognized heading starts its own block: flush the
                # in-flight block (whether it had body or was a bare heading)
                # and open a fresh one. A heading with no following body thus
                # becomes a standalone block whose content is just the heading
                # line, matching the native docx parser's behaviour.
                _flush_block()
                _open_block(clean_heading, heading_level, parents, heading_text)
                _record_position(item)

                if not doc_title and heading_level == 1:
                    doc_title = clean_heading
                continue

            if item_type == "text":
                if _append_text(_coerce_text(item)):
                    _record_position(item)
                continue

            if item_type == "list":
                items = item.get("list_items")
                if isinstance(items, list):
                    text = "\n".join(str(x) for x in items if str(x).strip())
                else:
                    text = _coerce_text(item)
                if _append_text(text):
                    _record_position(item)
                continue

            if item_type == "code":
                parts = [
                    *_as_str_list(item.get("code_caption")),
                    item.get("code_body") or _coerce_text(item),
                    *_as_str_list(item.get("code_footnote")),
                ]
                if _append_text("\n".join(p for p in parts if p)):
                    _record_position(item)
                continue

            if item_type == "equation":
                latex_raw = _coerce_text(item)
                if not latex_raw:
                    # Spec compliance fix: empty equation must not enter sidecar.
                    # Local drop of a known type, like the empty-table branch in
                    # ``_build_ir_table``: a debug breadcrumb, not the summary
                    # below, which is reserved for content the dispatch could
                    # not map at all.
                    logger.debug(
                        "[mineru_ir_builder] %r: dropping empty equation item "
                        "(page_idx=%s, self_ref=%s)",
                        document_name,
                        item.get("page_idx"),
                        _content_list_self_ref(item_index),
                    )
                    continue
                # Preserve MinerU's raw latex (including any ``$$``/``$``
                # wrappers); the writer strips them when emitting
                # equations.json so blocks.jsonl shows the raw form while
                # the per-equation sidecar holds clean latex.
                latex = latex_raw.strip()
                is_block = _is_block_equation(item)
                caption = str(item.get("caption") or "")
                placeholder = _next_key("eq")
                token = "EQ" if is_block else "EQI"
                cb_equations.append(
                    IREquation(
                        placeholder_key=placeholder,
                        latex=latex,
                        is_block=is_block,
                        caption=caption,
                        footnotes=_as_str_list(item.get("footnotes")),
                        self_ref=_content_list_self_ref(item_index) if is_block else "",
                    )
                )
                cb_lines.append(f"{{{{{token}:{placeholder}}}}}")
                _record_position(item)
                continue

            if item_type == "table":
                table = self._build_ir_table(item)
                if table is None:
                    # Empty body — _build_ir_table already logged the drop.
                    # No placeholder for the table itself, but a caption or
                    # footnote it carries is still document text.
                    leftover = [
                        *_as_str_list(item.get("caption") or item.get("table_caption")),
                        *_as_str_list(
                            item.get("table_footnote") or item.get("footnotes")
                        ),
                    ]
                    if _append_text("\n".join(leftover)):
                        _record_position(item)
                    continue
                placeholder = _next_key("tb")
                table.placeholder_key = placeholder
                table.self_ref = _content_list_self_ref(item_index)
                cb_tables.append(table)
                cb_lines.append(f"{{{{TBL:{placeholder}}}}}")
                _record_position(item)
                continue

            if item_type in {"image", "picture", "drawing", "chart"}:
                drawing, asset = self._build_ir_drawing(item, raw_dir, seen_assets)
                placeholder = _next_key("im")
                drawing.placeholder_key = placeholder
                drawing.self_ref = _content_list_self_ref(item_index)
                if asset is not None and asset.ref not in {a.ref for a in assets}:
                    assets.append(asset)
                cb_drawings.append(drawing)
                cb_lines.append(f"{{{{IMG:{placeholder}}}}}")
                # MinerU fills a text payload when the model recognised the
                # picture's data (a chart's data table, OCR'd labels). Keep it
                # in the block body — it is the only retrievable form of that
                # text when no VLM analysis runs. Reuse ``_coerce_text`` rather
                # than reading ``content`` alone: it covers the other keys the
                # text fallback used to reach for these items, and its
                # ``isinstance(val, str)`` guard keeps a non-string payload
                # (the v2 content_list shape) from entering the body as a repr.
                body_text = _coerce_text(item).strip()
                if body_text:
                    cb_lines.append(body_text)
                _record_position(item)
                continue

            # Fallback: serialize unknown items as plain text so we don't
            # silently drop information. Position only recorded when the
            # fallback actually contributed text — empty unknown items must
            # not leak their page_idx into the current block.
            if _append_text(_coerce_text(item)):
                _record_position(item)
            elif item_type not in _KNOWN_EMPTY_TYPES:
                # ``self_ref`` and the key set are the diagnostic part: they
                # point at the offending item in content_list.json and name the
                # payload shape the dispatch does not know yet. Neither carries
                # document content.
                logger.debug(
                    "[mineru_ir_builder] %r: dropping item with no usable text "
                    "(type=%s, page_idx=%s, self_ref=%s, keys=%s)",
                    document_name,
                    item_type,
                    item.get("page_idx"),
                    _content_list_self_ref(item_index),
                    sorted(item),
                )
                dropped_by_type[item_type] = dropped_by_type.get(item_type, 0) + 1

        _flush_block()

        # The per-item breadcrumbs above are DEBUG, which a deployment running
        # at INFO never sees — an operator would have to suspect the loss first
        # and re-parse the document to confirm it. Summarize once per document
        # at WARNING so an unmapped item type is visible on the first ingest,
        # naming the types to go looking for. Silent when nothing was dropped.
        # ``document_name`` is part of every one of these lines: parse workers
        # run concurrently (``max_parallel_insert``) and neither log formatter
        # carries per-document context, so without it an interleaved batch
        # reports a loss the operator cannot attribute to an input file.
        if dropped_by_type:
            logger.warning(
                "[mineru_ir_builder] %r: %d content_list item(s) dropped with "
                "no usable text: %s",
                document_name,
                sum(dropped_by_type.values()),
                ", ".join(
                    f"{t or '<untyped>'}={n}"
                    for t, n in sorted(dropped_by_type.items())
                ),
            )

        if not doc_title:
            doc_title = Path(document_name).stem or document_name

        split_option: dict[str, Any] = {}
        if self.engine_version:
            split_option["engine_version"] = self.engine_version
        # Reserved hook for later: detect OCR flag from middle.json / config.

        return IRDoc(
            document_name=document_name,
            document_format=document_format,
            doc_title=doc_title,
            split_option=split_option,
            blocks=blocks,
            assets=assets,
            bbox_attributes=dict(self.bbox_attributes),
        )

    # ------------------------------------------------------------------
    # Tables / drawings
    # ------------------------------------------------------------------

    def _build_ir_table(self, item: dict) -> IRTable | None:
        rows: list[list[str]] | None = None
        html: str | None = None
        body_override: str | None = None
        body_field = item.get("rows")
        body = body_field if body_field is not None else item.get("table_body")

        if isinstance(body, list):
            rows = _normalize_grid(body)
        elif isinstance(body, str):
            stripped = body.strip()
            is_html_payload = looks_like_html_table_payload(stripped)
            if is_html_payload:
                # MinerU's table model sometimes wraps output in a
                # ``<html><body>…</body></html>`` document; unwrap to the bare
                # ``<table>…</table>`` so the sidecar ``content`` stays a single
                # clean table and the writer does not nest ``<table>`` wrappers.
                html = unwrap_html_table(stripped) or None
            elif stripped.startswith("[") and stripped.endswith("]"):
                try:
                    decoded = json.loads(stripped)
                    if isinstance(decoded, list):
                        rows = _normalize_grid(decoded)
                except json.JSONDecodeError:
                    pass
            if rows is None and html is None:
                # Non-HTML, non-JSON string (or JSON that failed to parse):
                # fall back to the raw payload as the html body.
                html = stripped or None
            if is_html_payload and html:
                # A blocks.jsonl <table> tag holds no line break: the P chunker
                # recovers paragraphs with split("\n"), so a table written across
                # lines would be read as prose and cut between arbitrary lines.
                # Line breaks are whitespace in HTML, so a space keeps the same
                # table. Accepted residue: in a <pre> or <textarea> cell a line
                # break is rendered and is lost here (its text stays); keeping it
                # requires distinguishing text from markup inside the cell.
                # The raw fallback above is not HTML: its line breaks separate
                # rows, so it keeps them.
                html = _flatten_line_breaks(html)
                # ``or None`` so a degenerate ``<table></table>`` (empty
                # inner body) falls back to rendering ``table.html`` in the
                # writer instead of emitting an empty ``body_override``.
                body_override = html_table_inner_body(html) or None
        elif isinstance(body, dict):
            grid = body.get("grid") or body.get("rows")
            if isinstance(grid, list):
                rows = _normalize_grid(grid)
            else:
                html = json.dumps(body, ensure_ascii=False)

        # MinerU occasionally emits table items with no usable body (e.g. when
        # a page number or blank region is misidentified as a table). Dropping
        # them here keeps the sidecar free of items that would later trip the
        # analyze worker's "missing table content" hard-failure path.
        if not _ir_table_body_has_content(rows, html):
            logger.debug(
                "[mineru_ir_builder] dropping empty table item "
                "(body type=%s, num_rows=%s, num_cols=%s)",
                type(body).__name__,
                item.get("num_rows"),
                item.get("num_cols"),
            )
            return None

        num_rows = int(item.get("num_rows") or (len(rows) if rows else 0) or 0)
        num_cols_default = max((len(r) for r in rows), default=0) if rows else 0
        num_cols = int(item.get("num_cols") or num_cols_default or 0)
        html_table_info: HTMLTableInfo | None = None
        if html and (num_rows <= 0 or num_cols <= 0):
            html_table_info = extract_html_table_info(html)
            if num_rows <= 0:
                num_rows = html_table_info.num_rows
            if num_cols <= 0:
                num_cols = html_table_info.num_cols

        captions = item.get("table_caption")
        caption = str(item.get("caption") or "")
        if not caption and isinstance(captions, list):
            caption = _join_captions(captions)

        # The header representation follows the table's format so merged-cell
        # semantics survive: HTML tables keep the raw ``<thead>…</thead>``
        # (preserving rowspan/colspan); grid/JSON tables keep a 2-D grid.
        table_header_raw = item.get("header")
        table_header: list[list[str]] | str | None = None
        if html:
            table_header = extract_thead_html(html)
            # Fallback: an HTML table whose markup carries no ``<thead>`` but for
            # which MinerU supplied a separate ``header`` grid keeps that grid —
            # the writer renders it to a (span-less) ``<thead>`` rather than
            # silently dropping the recovered header.
            if (
                table_header is None
                and isinstance(table_header_raw, list)
                and table_header_raw
            ):
                # Flatten cell line breaks so the writer's ``header_grid_to_thead_html``
                # emits a single-line ``<thead>`` in ``tables.json`` and split chunks.
                table_header = [
                    [_flatten_line_breaks(cell) for cell in row]
                    for row in _normalize_grid(table_header_raw)
                ]
        elif isinstance(table_header_raw, list) and table_header_raw:
            table_header = _normalize_grid(table_header_raw)

        return IRTable(
            placeholder_key="",  # filled by caller
            rows=rows,
            html=html,
            num_rows=num_rows,
            num_cols=num_cols,
            caption=caption,
            footnotes=_as_str_list(item.get("table_footnote") or item.get("footnotes")),
            table_header=table_header,
            body_override=body_override,
        )

    def _build_ir_drawing(
        self,
        item: dict,
        raw_dir: Path,
        seen: dict[str, str],
    ) -> tuple[IRDrawing, AssetSpec | None]:
        img_path = str(item.get("img_path") or item.get("path") or "")
        src_val = str(item.get("src") or "")
        captions = (
            item.get("image_caption")
            or item.get("chart_caption")
            or item.get("captions")
        )
        caption = str(item.get("caption") or "")
        if not caption and isinstance(captions, list):
            caption = _join_captions(captions)

        fmt = Path(img_path).suffix.lower().lstrip(".") if img_path else ""
        if not fmt:
            fmt = str(item.get("format") or "")

        asset: AssetSpec | None = None
        ref = ""
        if img_path:
            ref = img_path
            if ref in seen:
                # Already declared by a previous block; reuse name.
                pass
            else:
                # Asset source: file on disk inside raw_dir. ``img_path`` is
                # untrusted (it comes from MinerU's content_list.json or a
                # downloaded zip), so we go through a safe resolver that
                # refuses to escape ``raw_dir`` and mirrors the downloader's
                # storage layout for absolute-URL / templated references.
                local_path = _safe_local_asset_path(
                    raw_dir,
                    img_path,
                    image_url_template=self.image_url_template,
                )
                suggested_name = _suggested_asset_name(img_path, fmt, len(seen))
                asset = AssetSpec(
                    ref=ref,
                    suggested_name=suggested_name,
                    source=local_path
                    if local_path is not None and local_path.is_file()
                    else None,
                )
                seen[ref] = suggested_name

        drawing = IRDrawing(
            placeholder_key="",  # filled by caller
            asset_ref=ref,
            fmt=fmt,
            caption=caption,
            footnotes=_as_str_list(
                item.get("image_footnote")
                or item.get("chart_footnote")
                or item.get("footnotes")
            ),
            src=src_val,
        )
        return drawing, asset


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _detect_heading(item: dict, item_type: str) -> tuple[str, int]:
    """Return ``(heading_text, level)`` if ``item`` is a heading, else ``("", 0)``.

    A heading is either an explicit ``title``/``section_header`` block, or a
    ``text`` block whose ``text_level`` is positive (MinerU's convention).
    """
    if item_type in {"title", "section_header"}:
        text = _coerce_text(item).strip()
        level = max(int(item.get("text_level") or item.get("level") or 1), 1)
        return text, level
    if item_type == "text":
        try:
            tl = int(item.get("text_level") or 0)
        except (TypeError, ValueError):
            tl = 0
        if tl > 0:
            return _coerce_text(item).strip(), tl
    return "", 0


def _coerce_text(item: dict) -> str:
    for key in ("text", "content", "body", "code_body"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    s = str(value).strip()
    return [s] if s else []


def _join_captions(captions: list) -> str:
    """Join every non-blank caption entry with `` / ``.

    MinerU emits one list entry per caption block (not per wrapped line),
    so each entry is a whole caption; keep all of them, as the Docling
    builder does.
    """
    return " / ".join(_as_str_list(captions))


def _content_list_self_ref(index: int) -> str:
    return f"{CONTENT_LIST_FILENAME}#/{index}"


def _normalize_grid(grid: Any) -> list[list[str]]:
    out: list[list[str]] = []
    if not isinstance(grid, list):
        return out
    for row in grid:
        if not isinstance(row, list):
            continue
        out_row: list[str] = []
        for cell in row:
            if isinstance(cell, dict):
                out_row.append(str(cell.get("text", "")).strip())
            else:
                out_row.append(str(cell).strip())
        out.append(out_row)
    return out


def _flatten_line_breaks(text: str) -> str:
    """Replace CRLF, CR, and LF with single spaces for single-line sidecar tags."""
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _ir_table_body_has_content(rows: list[list[str]] | None, html: str | None) -> bool:
    """True iff the parsed table body carries any visible cell text or HTML."""
    if html and html.strip():
        return True
    if rows:
        for row in rows:
            for cell in row:
                if isinstance(cell, str) and cell.strip():
                    return True
    return False


def _is_block_equation(item: dict) -> bool:
    """Heuristic: MinerU's ``text_format`` distinguishes block vs inline.

    Fallback when absent: treat as block (most MinerU equation items in
    PDF context represent display equations); inline equations are usually
    embedded inside ``text`` items rather than first-class ``equation``
    items.
    """
    fmt = str(item.get("text_format") or "").lower()
    if fmt in {"inline", "inline_equation"}:
        return False
    if fmt in {"block", "block_equation", "display"}:
        return True
    return True


def _extract_page_anchor(item: dict) -> str | None:
    """Return a 1-based page anchor from MinerU's ``page_idx`` / ``page``.

    Always returns a string so ``blocks.jsonl`` carries a uniform anchor
    type across Roman / letter / numeric page labels. Integers are bumped
    to 1-based (``page_idx=0`` → ``"1"``); strings are stripped and passed
    through verbatim. Returns ``None`` when no usable page info is present.
    """
    page_raw = item.get("page_idx")
    if page_raw is None:
        page_raw = item.get("page")
    if isinstance(page_raw, bool):
        # bool is a subclass of int — guard so True/False don't sneak in.
        return None
    if isinstance(page_raw, int):
        return str(page_raw + 1 if page_raw >= 0 else page_raw)
    if isinstance(page_raw, str) and page_raw.strip():
        return page_raw.strip()
    return None


def _sort_page_anchors(pages: set[str]) -> list[str]:
    """Order page anchors using book pagination convention.

    Non-numeric labels (Roman preface pages ``i``/``ii``/``iv``…, letter
    pages like ``A``, ``B-1``) come first in lexical order; numeric labels
    follow, sorted by their integer value so ``"2"`` precedes ``"10"``.
    Mixing both kinds is safe — the bucketed key avoids the ``TypeError``
    that ``sorted({"ii", "1"})`` raises when ints and strings mix.
    """
    non_numeric = sorted(p for p in pages if not p.isdigit())
    numeric = sorted((p for p in pages if p.isdigit()), key=int)
    return non_numeric + numeric


def _extract_bbox_position(item: dict) -> IRPosition | None:
    """Build a fine-grained ``IRPosition`` when ``bbox`` is parseable.

    Returns ``None`` when ``bbox`` is missing or malformed; the caller then
    falls back to page-only tracking via :func:`_extract_page_anchor`.
    """
    bbox = item.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        coords = [float(x) for x in bbox[:4]]
    except (TypeError, ValueError):
        return None
    return IRPosition(type="bbox", anchor=_extract_page_anchor(item), range=coords)


def _safe_local_asset_path(
    raw_dir: Path,
    img_path: str,
    *,
    image_url_template: str = "",
) -> Path | None:
    """Resolve ``img_path`` to a concrete file location inside ``raw_dir``.

    ``img_path`` comes from MinerU's ``content_list.json`` and is therefore
    untrusted. This resolver mirrors :meth:`MinerURawClient._fetch_one_image`
    storage rules so the builder always looks where the downloader wrote
    the file:

    - absolute http(s) URLs and absolute filesystem paths
      → ``raw_dir/images/<basename>``;
    - any ref when ``MINERU_IMAGE_URL_TEMPLATE`` is configured (the
      downloader routes ALL refs — including relative ones — through
      :meth:`_image_dest_rel`) → ``raw_dir/images/<basename>``;
    - otherwise relative paths resolve under ``raw_dir`` with ``..``
      traversal refused and a final ``Path.relative_to`` check.

    Returns ``None`` when the candidate is unsafe or cannot be expressed
    inside ``raw_dir``. The caller treats ``None`` the same as "file missing"
    — the drawing tag still gets written, but no bytes are copied.
    """
    if not img_path:
        return None

    if img_path.startswith(("http://", "https://")):
        name = Path(urlparse(img_path).path).name
        return raw_dir / "images" / name if name else None

    if os.path.isabs(img_path):
        # Absolute filesystem path in img_path is never trusted to point
        # outside raw_dir; mirror the downloader's basename rule.
        name = Path(img_path).name
        return raw_dir / "images" / name if name else None

    if image_url_template:
        # Templated mode: downloader stored every ref (incl. relative) at
        # images/<basename>, so we must look there too.
        name = Path(img_path).name
        return raw_dir / "images" / name if name else None

    normalized = os.path.normpath(img_path)
    # normpath folds every inner ``..``, so a parent reference can only remain
    # as the leading component; match that component, not the two-character
    # prefix, so names such as ``..assets/fig.png`` stay inside ``raw_dir``.
    if (
        normalized == os.pardir
        or normalized.startswith(os.pardir + os.sep)
        or os.path.isabs(normalized)
    ):
        return None
    candidate = (raw_dir / normalized).resolve()
    try:
        candidate.relative_to(raw_dir.resolve())
    except ValueError:
        return None
    return candidate


def _suggested_asset_name(img_path: str, fmt: str, seen_count: int) -> str:
    """Pick an in-assets-dir filename for an asset.

    For URL refs, use the URL path's basename so we get a useful filename
    (``foo.png`` rather than the whole URL). For local refs, the regular
    basename. Falls back to ``image-<n>[.fmt]`` when nothing usable.
    """
    if img_path.startswith(("http://", "https://")):
        name = Path(urlparse(img_path).path).name
    else:
        name = Path(img_path).name
    if name:
        return name
    return f"image-{seen_count + 1}{('.' + fmt) if fmt else ''}"


__all__ = ["MinerUIRBuilder"]
