"""PaddleOCR-VL IR builder: ``<stem>.json`` (+ images/) → :class:`IRDoc`.

Input contract: a ``*.paddleocr_vl_raw/`` directory written by
:class:`PaddleOCRVLRawClient`: the critical JSON named in ``_manifest.json``
holds the service's ``result``, one ``layoutParsingResults`` entry per page,
each with ``prunedResult.parsing_res_list`` (layout blocks in reading order)
and ``markdown`` (``text`` plus ``images`` mapped to files in the bundle).

Conversion rules (the same block model as the MinerU adapter):

- ``doc_title`` / ``paragraph_title`` start a NEW block. The level comes from
  the page markdown, where the service renders each title with its
  ``#``-depth; a title the markdown does not show falls back to 1 for
  ``doc_title`` and 2 otherwise.
- Every other block is MERGED into the current block. Content before the
  first title lands in a ``Preface/Uncategorized`` block at level 0.
- ``table`` → IRTable (HTML kept verbatim) + ``{{TBL:k}}``.
- ``image`` / ``chart`` → IRDrawing + ``{{IMG:k}}``; the asset is the stored
  image whose name carries the block's box. Recognised chart text, if any,
  follows the placeholder.
- ``display_formula`` → block IREquation + ``{{EQ:k}}``; a following
  ``formula_number`` becomes its caption. Inline formulas stay as ``$…$``
  inside text.
- ``figure_title`` next to a table or picture becomes its caption: one
  starting with "Table" pairs with a table (after it, else before), one
  starting with "Figure" with a picture (before it, else after), see
  ``_assign_captions``; otherwise it is kept as text.
- Page furniture (``number``, ``header``, ``footer``, ``header_image``,
  ``footer_image``) is dropped.
- Each block's box becomes ``IRPosition(type="bbox", anchor=<page>,
  range=[x0, y0, x1, y1])`` scaled to 0-1000 by the page size, so
  ``bbox_attributes`` is ``{"origin": "LEFTTOP", "max": 1000}`` for every
  page whatever its pixel size.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from lightrag.parser._html_table import (
    extract_html_table_info,
    extract_thead_html,
    html_table_inner_body,
    unwrap_html_table,
)
from lightrag.parser._markdown import render_heading_line
from lightrag.parser.external._manifest import load_manifest
from lightrag.parser.external.paddleocr_vl import MANIFEST_ENGINE
from lightrag.sidecar.placeholders import PLACEHOLDER_TOKEN_RE
from lightrag.sidecar.ir import (
    AssetSpec,
    IRBlock,
    IRDoc,
    IRDrawing,
    IREquation,
    IRPosition,
    IRTable,
)
from lightrag.utils import logger

PREFACE_HEADING = "Preface/Uncategorized"
BBOX_ATTRIBUTES = {"origin": "LEFTTOP", "max": 1000}

TITLE_LABELS = frozenset({"doc_title", "paragraph_title"})
FURNITURE_LABELS = frozenset(
    {"number", "header", "footer", "header_image", "footer_image"}
)
DRAWING_LABELS = frozenset({"image", "chart"})
EQUATION_LABELS = frozenset({"display_formula", "formula"})
CAPTION_LABEL = "figure_title"
FORMULA_NUMBER_LABEL = "formula_number"

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_IMAGE_BOX = re.compile(r"_box_(\d+)_(\d+)_(\d+)_(\d+)\.[A-Za-z0-9]+$")
_TABLE_CAPTION = re.compile(r"^(table|tab\.|表)", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(r"^(figure|fig\.|图)", re.IGNORECASE)


class PaddleOCRVLIRBuilder:
    """Stateless except for env-driven config. Reusable across calls."""

    def __init__(self) -> None:
        self.engine_version = os.getenv("PADDLEOCR_VL_ENGINE_VERSION", "").strip()

    def normalize_from_workdir(self, raw_dir: Path, *, document_name: str) -> IRDoc:
        manifest = load_manifest(raw_dir, expected_engine=MANIFEST_ENGINE)
        if manifest is None:
            raise FileNotFoundError(
                f"PaddleOCR-VL raw bundle at {raw_dir} has no valid manifest"
            )
        main_json = raw_dir / manifest.critical_file.path
        result = json.loads(main_json.read_text(encoding="utf-8"))
        pages = result.get("layoutParsingResults") if isinstance(result, dict) else None
        if not isinstance(pages, list):
            raise ValueError(
                f"PaddleOCR-VL bundle JSON malformed (no layoutParsingResults) "
                f"at {main_json}"
            )
        return self._normalize_pages(pages, raw_dir, document_name=document_name)

    def _normalize_pages(
        self, pages: list[Any], raw_dir: Path, *, document_name: str
    ) -> IRDoc:
        state = _BlockState(reserved_keys=_tokens_in_text(pages))
        assets: list[AssetSpec] = []
        doc_title = ""

        for page_number, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                continue
            pruned = page.get("prunedResult") or {}
            width = _positive_number(pruned.get("width"))
            height = _positive_number(pruned.get("height"))
            markdown = (
                page.get("markdown") if isinstance(page.get("markdown"), dict) else {}
            )
            title_levels = _markdown_title_levels(markdown.get("text") or "")
            images = _page_image_files(markdown.get("images"))
            items = [
                b
                for b in pruned.get("parsing_res_list") or []
                if isinstance(b, dict)
                and str(b.get("block_label") or "") not in FURNITURE_LABELS
            ]
            captions = _assign_captions(items)

            for index, item in enumerate(items):
                label = str(item.get("block_label") or "")
                content = str(item.get("block_content") or "")
                position = _bbox_position(item, page_number, width, height)

                if index in captions.consumed:
                    continue

                if label in TITLE_LABELS:
                    heading = " ".join(content.split())
                    if not heading:
                        continue
                    level = title_levels.take(heading) or (
                        1 if label == "doc_title" else 2
                    )
                    state.open_heading(heading, level, position)
                    if not doc_title and level == 1:
                        doc_title = heading
                    continue

                if label == "table":
                    table = _build_table(content, captions.of(index))
                    if table is not None:
                        state.add_table(table, position)
                    continue

                if label in DRAWING_LABELS:
                    asset = _image_asset(item, page_number, images, raw_dir)
                    if asset is not None and asset.ref not in {a.ref for a in assets}:
                        assets.append(asset)
                    state.add_drawing(
                        IRDrawing(
                            placeholder_key="",
                            asset_ref=asset.ref if asset else "",
                            fmt=Path(asset.suggested_name).suffix.lstrip(".")
                            if asset
                            else "",
                            caption=captions.of(index),
                        ),
                        content.strip(),
                        position,
                    )
                    continue

                if label in EQUATION_LABELS:
                    if content.strip():
                        state.add_equation(content.strip(), position)
                    continue

                if label == FORMULA_NUMBER_LABEL and state.caption_last_equation(
                    content.strip()
                ):
                    continue

                state.add_text(content, position)

        state.flush()
        if not doc_title:
            doc_title = Path(document_name).stem or document_name
        split_option: dict[str, Any] = {}
        if self.engine_version:
            split_option["engine_version"] = self.engine_version
        return IRDoc(
            document_name=document_name,
            document_format=Path(document_name).suffix.lower().lstrip("."),
            doc_title=doc_title,
            split_option=split_option,
            blocks=state.blocks,
            assets=assets,
            bbox_attributes=dict(BBOX_ATTRIBUTES),
        )


class _BlockState:
    """Accumulates the in-flight block and emits it on the next title."""

    def __init__(self, reserved_keys: frozenset[str] = frozenset()) -> None:
        self.blocks: list[IRBlock] = []
        self._stack: list[tuple[int, str]] = []
        self._counter = 0
        # Placeholder keys already written as text in the document: the writer
        # cannot tell those from generated tokens, so they are never allocated.
        self._reserved = reserved_keys
        self._heading = PREFACE_HEADING
        self._level = 0
        self._parents: list[str] = []
        self._reset()

    def _reset(self) -> None:
        self._lines: list[str] = []
        self._tables: list[IRTable] = []
        self._drawings: list[IRDrawing] = []
        self._equations: list[IREquation] = []
        self._positions: list[IRPosition] = []

    def _key(self, prefix: str) -> str:
        while True:
            self._counter += 1
            key = f"{prefix}{self._counter}"
            if key not in self._reserved:
                return key

    def _place(self, position: IRPosition | None) -> None:
        if position is not None:
            self._positions.append(position)

    def open_heading(
        self, heading: str, level: int, position: IRPosition | None
    ) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        parents = [h for _, h in self._stack]
        self._stack.append((level, heading))
        self.flush()
        self._heading, self._level, self._parents = heading, level, parents
        self._lines.append(render_heading_line(level, heading))
        self._place(position)

    def add_text(self, text: str, position: IRPosition | None) -> None:
        if text.strip():
            self._lines.append(text.strip())
            self._place(position)

    def add_table(self, table: IRTable, position: IRPosition | None) -> None:
        table.placeholder_key = self._key("tb")
        self._tables.append(table)
        self._lines.append(f"{{{{TBL:{table.placeholder_key}}}}}")
        self._place(position)

    def add_drawing(
        self, drawing: IRDrawing, body_text: str, position: IRPosition | None
    ) -> None:
        drawing.placeholder_key = self._key("im")
        self._drawings.append(drawing)
        self._lines.append(f"{{{{IMG:{drawing.placeholder_key}}}}}")
        if body_text:
            self._lines.append(body_text)
        self._place(position)

    def add_equation(self, latex: str, position: IRPosition | None) -> None:
        key = self._key("eq")
        self._equations.append(IREquation(placeholder_key=key, latex=latex))
        self._lines.append(f"{{{{EQ:{key}}}}}")
        self._place(position)

    def caption_last_equation(self, number: str) -> bool:
        """Attach a formula number to the equation just before it."""
        if (
            number
            and self._equations
            and not self._equations[-1].caption
            and self._lines
            and self._lines[-1] == f"{{{{EQ:{self._equations[-1].placeholder_key}}}}}"
        ):
            self._equations[-1].caption = number
            return True
        return False

    def flush(self) -> None:
        if self._lines or self._tables or self._drawings or self._equations:
            self.blocks.append(
                IRBlock(
                    content_template="\n".join(self._lines),
                    heading=self._heading,
                    level=self._level,
                    parent_headings=list(self._parents),
                    positions=list(self._positions),
                    tables=list(self._tables),
                    drawings=list(self._drawings),
                    equations=list(self._equations),
                )
            )
        self._reset()


def _tokens_in_text(pages: list[Any]) -> frozenset[str]:
    """Keys of placeholder-shaped tokens (``{{IMG:k}}`` ...) in any block text."""
    keys: set[str] = set()
    for page in pages:
        pruned = page.get("prunedResult") if isinstance(page, dict) else None
        blocks = pruned.get("parsing_res_list") if isinstance(pruned, dict) else None
        for block in blocks or []:
            if isinstance(block, dict):
                text = str(block.get("block_content") or "")
                keys.update(m.group(2) for m in PLACEHOLDER_TOKEN_RE.finditer(text))
    return frozenset(keys)


class _TitleLevels:
    """Markdown title levels of one page, consumed in reading order."""

    def __init__(self, entries: list[tuple[str, int]]) -> None:
        self._entries = entries
        self._used = [False] * len(entries)

    def take(self, heading: str) -> int:
        for i, (text, level) in enumerate(self._entries):
            if not self._used[i] and text == heading:
                self._used[i] = True
                return level
        return 0


def _markdown_title_levels(markdown_text: str) -> _TitleLevels:
    entries = []
    for line in markdown_text.splitlines():
        match = _MD_HEADING.match(line.strip())
        if match:
            entries.append((" ".join(match.group(2).split()), len(match.group(1))))
    return _TitleLevels(entries)


class _Captions:
    def __init__(self) -> None:
        self.by_target: dict[int, str] = {}
        self.consumed: set[int] = set()

    def of(self, index: int) -> str:
        return self.by_target.get(index, "")


def _assign_captions(items: list[dict]) -> _Captions:
    """Pair each ``figure_title`` with the adjacent table or picture.

    The caption's own words decide what it may describe: one starting with
    "Table" / "Tab." / "表" goes to a table, one starting with "Figure" /
    "Fig." / "图" to a picture. A table caption usually sits above its table
    and a figure caption below its picture, so each kind is tried on that side
    first. A caption with neither word tries the block after it for a table,
    then the block before it for a picture. A caption that pairs with nothing
    stays text.
    """
    captions = _Captions()

    def _kind(i: int) -> str:
        if not 0 <= i < len(items):
            return ""
        label = str(items[i].get("block_label") or "")
        if label in DRAWING_LABELS:
            return "picture"
        content = str(items[i].get("block_content") or "")
        # Only a table that will actually be built can take a caption.
        if label == "table" and "<table" in content.lower():
            return "table"
        return ""

    for i, item in enumerate(items):
        if str(item.get("block_label") or "") != CAPTION_LABEL:
            continue
        text = " ".join(str(item.get("block_content") or "").split())
        if not text:
            continue
        if _TABLE_CAPTION.match(text):
            order = [(i + 1, "table"), (i - 1, "table")]
        elif _FIGURE_CAPTION.match(text):
            order = [(i - 1, "picture"), (i + 1, "picture")]
        else:
            order = [(i + 1, "table"), (i - 1, "picture")]
        for target, kind in order:
            if _kind(target) == kind and target not in captions.by_target:
                captions.by_target[target] = text
                captions.consumed.add(i)
                break
    return captions


def _build_table(content: str, caption: str) -> IRTable | None:
    html = unwrap_html_table(content.strip()) or None
    if not html:
        logger.debug("[paddleocr_vl_ir_builder] dropping table block with no HTML")
        return None
    info = extract_html_table_info(html)
    return IRTable(
        placeholder_key="",
        html=html,
        num_rows=info.num_rows,
        num_cols=info.num_cols,
        caption=caption,
        table_header=extract_thead_html(html),
        body_override=html_table_inner_body(html) or None,
    )


def _page_image_files(images: Any) -> dict[tuple[int, int, int, int], str]:
    """Stored image paths keyed by the box encoded in the service's name."""
    by_box: dict[tuple[int, int, int, int], str] = {}
    if not isinstance(images, dict):
        return by_box
    for key, stored in images.items():
        match = _IMAGE_BOX.search(str(key))
        if match and isinstance(stored, str):
            by_box[tuple(int(v) for v in match.groups())] = stored
    return by_box


def _image_asset(
    item: dict,
    page_number: int,
    images: dict[tuple[int, int, int, int], str],
    raw_dir: Path,
) -> AssetSpec | None:
    box = _int_box(item.get("block_bbox"))
    stored = images.get(box) if box else None
    if not stored:
        return None
    path = (raw_dir / stored).resolve()
    if not path.is_relative_to(raw_dir.resolve()) or not path.is_file():
        return None
    return AssetSpec(
        ref=stored,
        suggested_name=f"p{page_number}_{path.name}",
        source=path,
    )


def _bbox_position(
    item: dict, page_number: int, width: float | None, height: float | None
) -> IRPosition:
    box = _int_box(item.get("block_bbox"))
    if box is None or width is None or height is None:
        return IRPosition(type="bbox", anchor=str(page_number))
    x0, y0, x1, y1 = box
    scaled = [
        round(x0 * 1000 / width),
        round(y0 * 1000 / height),
        round(x1 * 1000 / width),
        round(y1 * 1000 / height),
    ]
    return IRPosition(type="bbox", anchor=str(page_number), range=scaled)


def _int_box(value: Any) -> tuple[int, int, int, int] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        return tuple(int(round(float(v))) for v in value[:4])  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _positive_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
