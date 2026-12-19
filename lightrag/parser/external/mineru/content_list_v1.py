"""Clean-room content_list V1 renderer for ``docvortex.middle`` schema 2.0.

Renders the ``middle_json.json`` envelope produced by MinerU 4.0's V1 API
into the flat ``content_list.json`` vocabulary consumed by
``lightrag.parser.external.mineru.ir_builder.MinerUIRBuilder``.

Provenance: an original implementation written from the behavior spec in
``docs/design/MinerUContentListV1.md`` (input contract, dispatch table, inline
rules, accepted residues). No code is copied from MinerU (Apache-2.0 with
additional commercial terms) or DocVortex (MIT); those projects were consulted
only to verify semantics.

Caller contract:
- Pure function: no IO and no environment reads. The caller reads the JSON,
  calls :func:`render_content_list_v1`, and writes the returned list.
- Raises ``RuntimeError`` on an unsupported schema/version, a malformed
  envelope, or a malformed block (fail closed). A well-formed block of unknown
  type is skipped with a warning so minor upstream additions stay
  forward-compatible.
- ``bbox`` is truncated to ``int(v * 1000)`` (toward zero, NOT rounded) and
  the key is omitted when absent; ``page_idx`` passes through zero-based.
- ``image_base64`` is ignored: the materialized ZIP clears it, so only
  ``image_path`` / ``image_url`` carry a usable source (design doc, accepted
  residues).
"""

from __future__ import annotations

import html
import re

from lightrag.utils import logger

__all__ = ["render_content_list_v1"]

_SCHEMA = "docvortex.middle"
_SCHEMA_VERSION = "2.0"

# Conservative markdown specials escaped in plain text spans (design doc).
_ESCAPE_RE = re.compile(r"([*_`~$])")
_EQ_RE = re.compile(r"<eq>(.*?)</eq>", re.IGNORECASE | re.DOTALL)
_BACKTICK_RUN_RE = re.compile(r"`+")
_UNESCAPED_BRACKET_RE = re.compile(r"(?<!\\)([\[\]])")
_PAGE_TOKEN_RE = re.compile(r"(?:\d+|[ivxlcdm]+|[A-Za-z])", re.IGNORECASE)

_SIMPLE_WRAPPERS = {
    frozenset({"bold"}): "**",
    frozenset({"italic"}): "*",
    frozenset({"bold", "italic"}): "***",
    frozenset({"strikethrough"}): "~~",
}
_AUX_TYPES = frozenset({"header", "footer", "page_number", "aside_text"})


def render_content_list_v1(middle: dict) -> list[dict]:
    """Render a ``docvortex.middle`` 2.0 envelope to content_list V1 items.

    Raises ``RuntimeError`` on an unsupported schema/version, a malformed
    envelope, or a malformed block. Pages and blocks are emitted in their
    given order; consecutive ``ref_text`` blocks on a page are grouped into
    one ``list`` item.
    """
    _validate_envelope(middle)
    output: list[dict] = []
    for page in middle["pages"]:
        page_idx = page["page_idx"]
        ref_group: list[dict] = []
        for block_pos, block in enumerate(page["blocks"]):
            if not isinstance(block, dict) or not isinstance(block.get("type"), str):
                raise RuntimeError(
                    f"malformed middle_json block (page_idx={page_idx}, "
                    f"block_pos={block_pos}): expected a dict with a str 'type'"
                )
            if block["type"] == "ref_text":
                ref_group.append(block)
                continue
            if ref_group:
                output.append(_render_ref_group(ref_group, page_idx))
                ref_group = []
            try:
                item = _render_block(block, page_idx)
            except (KeyError, AttributeError, TypeError) as exc:
                raise RuntimeError(
                    f"malformed {block['type']!r} block (page_idx={page_idx}): {exc}"
                ) from exc
            if item is not None:
                output.append(item)
        if ref_group:
            output.append(_render_ref_group(ref_group, page_idx))
    return output


def _validate_envelope(middle: dict) -> None:
    if not isinstance(middle, dict):
        raise RuntimeError("middle_json must be a JSON object")
    if middle.get("schema") != _SCHEMA:
        raise RuntimeError(f"unsupported middle_json schema: {middle.get('schema')!r}")
    if middle.get("schema_version") != _SCHEMA_VERSION:
        raise RuntimeError(
            f"unsupported middle_json schema_version: {middle.get('schema_version')!r}"
        )
    pages = middle.get("pages")
    if not isinstance(pages, list):
        raise RuntimeError("middle_json envelope is missing a 'pages' list")
    for page in pages:
        if (
            not isinstance(page, dict)
            or not isinstance(page.get("page_idx"), int)
            or not isinstance(page.get("blocks"), list)
        ):
            raise RuntimeError(
                "malformed middle_json page: expected int page_idx and list blocks"
            )


def _render_block(block: dict, page_idx: int) -> dict | None:
    btype = block.get("type")
    if btype == "doc_title":
        item = {
            "type": "text",
            "text": _render_spans(block.get("content") or []),
            "text_level": 1,
        }
        _add_anchor(item, block)
    elif btype == "paragraph_title":
        item = {
            "type": "text",
            "text": _render_spans(block.get("content") or []),
            "text_level": block["level"],
        }
        _add_anchor(item, block)
    elif btype == "text":
        item = {"type": "text", "text": _render_spans(block.get("content") or [])}
        _add_anchor(item, block)
    elif btype in _AUX_TYPES:
        item = {"type": btype, "text": _render_spans(block.get("content") or [])}
    elif btype == "page_footnote":
        item = {
            "type": "page_footnote",
            "text": _render_spans(block.get("content") or []),
        }
        _add_anchor(item, block)
    elif btype == "equation":
        item = _render_equation(block)
    elif btype in ("image", "table", "chart"):
        item = _render_visual(block)
    elif btype == "code":
        item = _render_code(block)
    elif btype == "list":
        item = _render_list(block)
    elif btype == "index":
        item = _render_index(block)
    else:
        logger.warning(
            "[content_list_v1] skipping unknown block type %r (page_idx=%s)",
            btype,
            page_idx,
        )
        return None
    return _finalize(item, block, page_idx)


def _finalize(item: dict, block: dict, page_idx: int) -> dict:
    bbox = block.get("bbox")
    if bbox is not None:
        item["bbox"] = [int(v * 1000) for v in bbox]
    item["page_idx"] = page_idx
    return item


def _add_anchor(item: dict, block: dict) -> None:
    anchor = block.get("anchor")
    if anchor:
        item["anchor"] = anchor


def _resolve_image(payload: dict) -> str:
    return payload.get("image_path") or payload.get("image_url") or ""


def _render_equation(block: dict) -> dict:
    item = {"type": "equation", "img_path": _resolve_image(block)}
    latex = (block.get("content") or "").strip()
    if latex:
        item["text"] = latex
        item["text_format"] = "latex"
    return item


def _visual_parts(block: dict) -> tuple[dict, list[dict], list[dict]]:
    ptype = block["type"]
    body_types = {f"{ptype}_body"}
    if ptype == "code":
        body_types.add("algorithm_body")
    body = None
    captions: list[dict] = []
    footnotes: list[dict] = []
    for child in block.get("content") or []:
        ctype = child.get("type")
        if ctype in body_types:
            if body is None:
                body = child
        elif ctype == f"{ptype}_caption":
            captions.append(child)
        elif ctype == f"{ptype}_footnote":
            footnotes.append(child)
    if body is None:
        raise RuntimeError(f"visual block {ptype!r} has no body child")
    return body, captions, footnotes


def _annotation_texts(annotations: list[dict]) -> list[str]:
    ordered = sorted(
        enumerate(annotations),
        key=lambda pc: (
            pc[1].get("index") is None,
            pc[1].get("index") if pc[1].get("index") is not None else 0,
            pc[0],
        ),
    )
    return [_render_spans(a.get("content") or []) for _, a in ordered]


def _render_visual(block: dict) -> dict:
    btype = block["type"]
    body, captions, footnotes = _visual_parts(block)
    img_path = _resolve_image(body)
    embedded = _render_embedded(body.get("content") or "")
    if btype == "image":
        item = {
            "type": "image",
            "img_path": img_path,
            "image_caption": _annotation_texts(captions),
            "image_footnote": _annotation_texts(footnotes),
        }
        if embedded:
            item["content"] = embedded
    elif btype == "table":
        item = {
            "type": "table",
            "img_path": img_path,
            "table_caption": _annotation_texts(captions),
            "table_footnote": _annotation_texts(footnotes),
        }
        if embedded:
            item["table_body"] = embedded
    else:  # chart: content is always present, even when empty
        item = {
            "type": "chart",
            "img_path": img_path,
            "content": embedded,
            "chart_caption": _annotation_texts(captions),
            "chart_footnote": _annotation_texts(footnotes),
        }
    if block.get("sub_type"):
        item["sub_type"] = block["sub_type"]
    return item


def _render_code(block: dict) -> dict:
    body, captions, footnotes = _visual_parts(block)
    if body.get("type") == "algorithm_body":
        code_body = _render_spans(body.get("content") or [])
    else:
        code_body = body.get("content") or ""
    return {
        "type": "code",
        "sub_type": "algorithm" if block.get("sub_type") == "algorithm" else "code",
        "code_body": code_body,
        "code_caption": _annotation_texts(captions),
        "code_footnote": _annotation_texts(footnotes),
    }


def _render_list(block: dict) -> dict:
    leaves = _flatten_list(block.get("content") or [])
    return {
        "type": "list",
        "sub_type": str(block.get("sub_type") or "text"),
        "list_items": [
            _render_spans(leaf.get("content") or [])
            for leaf in leaves
            if leaf.get("content")
        ],
    }


def _flatten_list(children: list[dict]) -> list[dict]:
    out: list[dict] = []
    for child in children:
        if child.get("type") == "list":
            out.extend(_flatten_list(child.get("content") or []))
        else:
            out.append(child)
    return out


def _render_index(block: dict) -> dict:
    items: list[str] = []
    for leaf, depth in _flatten_index(block.get("content") or [], 0):
        spans = _index_label_spans(leaf.get("content") or [])
        label = _render_spans(spans).strip()
        if not label:
            continue
        if leaf.get("anchor"):
            label = f"[{label}](#{leaf['anchor']})"
        items.append("    " * depth + "- " + label)
    return {"type": "index", "list_items": items}


def _flatten_index(children: list[dict], depth: int) -> list[tuple[dict, int]]:
    out: list[tuple[dict, int]] = []
    for child in children:
        if child.get("type") == "index":
            out.extend(_flatten_index(child.get("content") or [], depth + 1))
        else:
            out.append((child, depth))
    return out


def _render_ref_group(blocks: list[dict], page_idx: int) -> dict:
    try:
        item = {
            "type": "list",
            "sub_type": "ref_text",
            "list_items": [
                _render_spans(b.get("content") or [])
                for b in blocks
                if b.get("content")
            ],
        }
        bboxes = [b["bbox"] for b in blocks if b.get("bbox") is not None]
        carrier: dict = {}
        if bboxes:
            carrier["bbox"] = [
                min(b[0] for b in bboxes),
                min(b[1] for b in bboxes),
                max(b[2] for b in bboxes),
                max(b[3] for b in bboxes),
            ]
        return _finalize(item, carrier, page_idx)
    except (KeyError, AttributeError, TypeError) as exc:
        raise RuntimeError(
            f"malformed ref_text group (page_idx={page_idx}): {exc}"
        ) from exc


def _render_embedded(content: str) -> str:
    if not content:
        return ""
    replaced = _EQ_RE.sub(lambda m: " $" + html.unescape(m.group(1)) + "$ ", content)
    return replaced.strip()


# ---------------------------------------------------------------------------
# Inline span rendering (docs/design/MinerUContentListV1.md)
# ---------------------------------------------------------------------------


def _render_spans(spans: list[dict]) -> str:
    parts: list[str] = []
    for span in spans:
        stype = span.get("type")
        if stype == "text":
            parts.append(_render_text_span(span))
        elif stype == "equation_inline":
            parts.append(f"${span.get('content') or ''}$")
        elif stype == "code_inline":
            parts.append(_render_code_inline(span.get("content") or ""))
        elif stype == "hyperlink":
            parts.append(_render_hyperlink(span))
        else:
            raise RuntimeError(f"unsupported inline span type: {stype!r}")
    return "".join(parts)


def _render_text_span(span: dict) -> str:
    content = span.get("content") or ""
    escaped = _ESCAPE_RE.sub(r"\\\1", content)
    return _apply_styles(escaped, span.get("styles") or [])


def _apply_styles(content: str, styles: list[str]) -> str:
    if not content or not styles:
        return content
    core = content.strip()
    if not core:
        return content
    lead = content[: len(content) - len(content.lstrip())]
    trail = content[len(content.rstrip()) :]
    wrapper = _SIMPLE_WRAPPERS.get(frozenset(styles))
    if wrapper is not None:
        return f"{lead}{wrapper}{core}{wrapper}{trail}"
    return lead + _html_styles(core, styles) + trail


def _html_styles(core: str, styles: list[str]) -> str:
    if "superscript" in styles:
        core = f"<sup>{core}</sup>"
    elif "subscript" in styles:
        core = f"<sub>{core}</sub>"
    if "underline" in styles:
        core = f"<u>{core}</u>"
    if "bold" in styles:
        core = f"<strong>{core}</strong>"
    if "italic" in styles or "emphasis" in styles:
        core = f"<em>{core}</em>"
    if "strikethrough" in styles:
        core = f"<s>{core}</s>"
    return core


def _render_code_inline(content: str) -> str:
    normalized = content.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    longest = max((len(m) for m in _BACKTICK_RUN_RE.findall(normalized)), default=0)
    fence = "`" * (longest + 1)
    if normalized.startswith(("`", " ")) or normalized.endswith(("`", " ")):
        return f"{fence} {normalized} {fence}"
    return f"{fence}{normalized}{fence}"


def _render_hyperlink(span: dict) -> str:
    label = _render_spans(span.get("content") or [])
    if not label:
        return ""
    url = span.get("url") or ""
    if not url or url == ".":
        return label
    safe_url = (
        url.replace("\\", "%5C")
        .replace(" ", "%20")
        .replace("(", "%28")
        .replace(")", "%29")
    )
    safe_label = _UNESCAPED_BRACKET_RE.sub(r"\\\1", label)
    return f"[{safe_label}]({safe_url})"


# ---------------------------------------------------------------------------
# Index page-tail stripping
# ---------------------------------------------------------------------------


def _span_plain_text(span: dict) -> str:
    if span.get("type") == "hyperlink":
        return "".join(_span_plain_text(c) for c in span.get("content") or [])
    return span.get("content") or ""


def _index_label_spans(spans: list[dict]) -> list[dict]:
    plain = "".join(_span_plain_text(s) for s in spans)
    if "\t" in plain:
        cut = plain.rfind("\t")
        tail = plain[cut + 1 :].strip()
        if tail and len(tail) <= 12 and _PAGE_TOKEN_RE.fullmatch(tail):
            spans = _cut_spans(spans, cut)
    return _tabs_to_spaces(spans)


def _cut_spans(spans: list[dict], limit: int) -> list[dict]:
    out: list[dict] = []
    for span in spans:
        if limit <= 0:
            break
        text = _span_plain_text(span)
        if len(text) <= limit:
            out.append(span)
            limit -= len(text)
        elif span.get("type") == "hyperlink":
            out.append(
                {**span, "content": _cut_spans(span.get("content") or [], limit)}
            )
            limit = 0
        else:
            out.append({**span, "content": (span.get("content") or "")[:limit]})
            limit = 0
    return out


def _tabs_to_spaces(spans: list[dict]) -> list[dict]:
    out: list[dict] = []
    for span in spans:
        stype = span.get("type")
        if stype == "text" and "\t" in (span.get("content") or ""):
            out.append({**span, "content": span["content"].replace("\t", " ")})
        elif stype == "hyperlink":
            out.append({**span, "content": _tabs_to_spaces(span.get("content") or [])})
        else:
            out.append(span)
    return out
