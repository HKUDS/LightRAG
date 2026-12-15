# MinerU Content List V1 Renderer

Read this before touching `lightrag/parser/external/mineru/content_list_v1.py`
or the caller seam in `lightrag/parser/external/mineru/client.py` that reads
`middle_json.json`, calls `render_content_list_v1`, and writes the returned
list as `content_list.json`. The module docstring states the caller rules;
this document carries the input contract, the dispatch vocabulary, the
inline-rendering rules, the fidelity boundary, the provenance decision and the
accepted residues.

## Why a renderer exists

MinerU 4.0's V1 API (`local_v1` mode) returns a self-contained ZIP whose
render source is `middle_json.json` — a `docvortex.middle` schema-2.0 envelope.
The 4.0 output has **no `content_list.json`**: Content List V1 survives upstream
only as an SDK renderer, not as an API output. LightRAG's IR builder
(`ir_builder.MinerUIRBuilder`) consumes the flat Content List V1 vocabulary, so
the client renders `middle_json.json` into that vocabulary before the existing
normalization and manifest steps run unchanged.

`middle_json` is the render source rather than `structured_content.json`
because `table_body` stays raw HTML there (the IR table object requires HTML;
`structured_content` GFM-converts simple tables), and bbox and spans are
unrendered raw material. It is the same source upstream's own Content List V1
renderer uses.

The renderer is a **pure function**: `render_content_list_v1(middle: dict) ->
list[dict]`, no IO and no environment reads. The client does the file IO
(read `raw_dir/middle_json.json` → `json.loads` → render → write
`raw_dir/content_list.json` with `ensure_ascii=False`) and lets `RuntimeError`
propagate. The renderer is a system boundary for external-server data, so
malformed input fails closed rather than escaping a raw `KeyError` /
`AttributeError` / `TypeError`.

## Input contract: docvortex.middle schema 2.0

Envelope:

```
{schema: "docvortex.middle", schema_version: "2.0",
 metadata: {file_suffix, producer: {name, version}, document?},
 extensions: {mineru: {tier, parse_mode}, docvortex_layout?: {...}},
 is_full_document: bool,
 pages: [{page_idx, blocks: [...]}]}
```

There is no `pdf_info` / `_backend` / `_version_name` / `page_size`.

- Top-level block: `{type, index (required, strictly increasing per page),
  bbox ([x0, y0, x1, y1] floats 0–1, required for pdf/ofd), ...}`.
- **16 top-level types**: `image`, `table`, `chart`, `text`, `equation`,
  `list`, `index`, `code`, `ref_text`, `header`, `footer`, `page_number`,
  `aside_text`, `page_footnote`, `doc_title`, `paragraph_title`.
- `InlineSpan` is one of:
  - `text` `{content: str, styles: [bold|italic|underline|emphasis|
    strikethrough|superscript|subscript]}`
  - `equation_inline` `{content: latex-no-delims}`
  - `code_inline` `{content: str}`
  - `hyperlink` `{url, content: [spans-no-nested-link]}`
- Content shapes:
  - `text` / `ref_text` / titles / aux / `page_footnote` → `content:
    InlineSpan[]` (+ optional `anchor` on text/titles/page_footnote).
  - `equation` → `content: str` (LaTeX) + optional image payload
    (`image_path` / `image_base64` / `image_url`).
  - `image` / `table` / `chart` / `code` → `content: [body, annotations...]`
    container.
  - `list` → `content: [TextBlock|RefTextBlock|ListBlock]` recursive
    (+ optional `sub_type`).
  - `index` → `content: [TextBlock|DocTitleBlock|ParagraphTitleBlock|
    IndexBlock]` recursive.
- Visual children: `image_body` `{content: str (OCR/description, may be ""),
  image payload}`; `table_body` `{content: str (raw HTML), image payload}`;
  `chart_body` `{content: str, image payload}`; `code_body` `{content: str}` /
  `algorithm_body` `{content: InlineSpan[]}`; `*_caption` / `*_footnote`
  `{content: InlineSpan[], anchor?, index?}`.
- `doc_title.level = 1`; `paragraph_title.level = 2–6`;
  `code.sub_type = "code" | "algorithm"` (`guess_lang` present for code,
  absent for algorithm).

## Envelope and block validation

Fail closed with `RuntimeError`; never let a raw field-access exception escape.

Envelope (`_validate_envelope`):

- `middle` must be a dict → else `RuntimeError("middle_json must be a JSON
  object")`.
- `schema == "docvortex.middle"` and `schema_version == "2.0"` → else
  `RuntimeError` naming the unsupported value.
- `pages` must be a list → else `RuntimeError`.
- Each page must be a dict with an **int** `page_idx` and a **list** `blocks`
  → else `RuntimeError("malformed middle_json page: ...")`.

Block structure (at dispatch, before any field access):

- Each block must be a **dict with a str `type`** → else `RuntimeError`
  carrying `page_idx` and the block position. A non-dict entry or a missing /
  non-str `type` is malformed structure, not an unknown type.
- Per-block field-access failures (`KeyError`, `AttributeError`, `TypeError`)
  raised while rendering a well-typed block — e.g. a `paragraph_title` missing
  `level`, a visual child that is not a dict, a `ref_text` whose `bbox` is not
  a coordinate list — are wrapped into `RuntimeError` carrying `page_idx` and
  the block type (or `ref_text group`). The wrap sits at the dispatch call site
  and inside `_render_ref_group` so both the mid-loop and the page-tail flush
  are covered.
- A **well-formed block of unknown type** (a str `type` the dispatch does not
  recognize) is **skipped with `logger.warning`**, not an error. This keeps
  minor upstream additions forward-compatible and mirrors the IR builder's
  unknown-type tolerance. The validation above deliberately runs first so an
  unknown type still skips while a malformed structure still fails closed.
- An unsupported **inline span type** raises `RuntimeError` (the span
  vocabulary is closed; there is no forward-compat skip for spans).

Pages and blocks are emitted in their given order; `index` is strictly
increasing upstream and is **not** re-sorted.

## Block dispatch

Common to every emitted item: `page_idx` (zero-based passthrough); `bbox` →
`[int(v * 1000) for v in bbox]` when present (**truncation toward zero, NOT
round**; `0.1239 → 123`, `0.9999 → 999`), key **omitted** when absent/None;
`anchor` passthrough when non-empty (text / titles / page_footnote).

| middle block | emitted content_list item(s) |
| --- | --- |
| `doc_title` | `{type: "text", text: render(content), text_level: 1, anchor?, bbox?, page_idx}` |
| `paragraph_title` | same with `text_level: level` (2–6; `level` required) |
| `text` | `{type: "text", text: render(content), anchor?, bbox?, page_idx}` |
| `ref_text` | GROUP consecutive ref_text blocks per page into ONE `{type: "list", sub_type: "ref_text", list_items: [...], bbox?: min-envelope, page_idx}` (see below) |
| `header` / `footer` / `page_number` / `aside_text` | `{type: <same>, text: render(content), bbox?, page_idx}` (no anchor) |
| `page_footnote` | `{type: "page_footnote", text: render(content), anchor?, bbox?, page_idx}` |
| `equation` | `{type: "equation", img_path: resolve_image(block), text?: content.strip() ONLY if non-empty, text_format?: "latex" alongside text, bbox?, page_idx}` |
| `image` | `{type: "image", img_path: resolve_image(body), image_caption: [str], image_footnote: [str], content?: render_embedded(body.content) ONLY if non-empty, sub_type?: parent.sub_type, bbox?, page_idx}` |
| `table` | `{type: "table", img_path: resolve_image(body), table_caption: [str], table_footnote: [str], table_body?: render_embedded(body.content) ONLY if non-empty, bbox?, page_idx}` |
| `chart` | `{type: "chart", img_path: resolve_image(body), content: render_embedded(body.content) ALWAYS (may be ""), chart_caption: [str], chart_footnote: [str], sub_type?, bbox?, page_idx}` |
| `code` | `{type: "code", sub_type: "algorithm" if parent.sub_type == "algorithm" else "code", code_body: raw for code_body / render(content) for algorithm_body, code_caption: [str], code_footnote: [str], bbox?, page_idx}`; `guess_lang` NOT emitted |
| `list` | `{type: "list", sub_type: str(block.sub_type or "text"), list_items: [render(leaf.content) per depth-first leaf with non-empty content], bbox?, page_idx}` |
| `index` | `{type: "index", list_items: [...], bbox?, page_idx}` (see below) |
| unknown type | skip + `logger.warning` |

`resolve_image(payload)` = `image_path` → `image_url` → `""`.
`image_base64` is ignored (see accepted residues).

### ref_text grouping

Consecutive `ref_text` blocks **on a page** are grouped into one `list` item
with `sub_type: "ref_text"`. `list_items` holds `render(b.content)` for each
member with non-empty content (empty members are filtered). The group `bbox`
is the min-envelope `(min x0, min y0, max x1, max y1)` over members that have a
bbox, then truncated by the common rule; omitted when no member has a bbox. A
non-ref_text block (or the end of the page) flushes the pending group before
the next item is emitted.

### Visual containers (image / table / chart / code)

The body is the single `*_body` child (`code` also accepts `algorithm_body`);
a container with no body child raises `RuntimeError`. Annotations are the
`*_caption` / `*_footnote` children. Caption and footnote arrays hold one
string per annotation, `render(content)`, **sorted by annotation `index`
ascending**: a missing `index` sorts **last**, ties break by source order, and
empty content yields `""` which is **kept** (not filtered). `sub_type` passes
through when truthy for image/table/chart; for code it is normalized to
`"algorithm"` or `"code"`. `image.content` and `table.table_body` are present
only when the embedded body is non-empty; `chart.content` is always present
even when empty.

### list

Depth-first flatten nested `list` children into leaves; emit
`render(leaf.content)` for each leaf with non-empty content. **No indentation
and no bullets are added** — leaf text keeps its own markers. `sub_type` is
`str(block.sub_type or "text")`.

### index

Depth-first flatten nested `index` children, tracking depth. Per leaf:
`label = render(content).strip()`, skip an empty label; strip a tab-suffixed
page-number tail (below); if the leaf has an `anchor`, wrap as
`[label](#anchor)`; the item is `"    " * depth + "- " + label` (4-space depth
indent, `"- "` marker).

Page-tail strip: take the plain text of the leaf's spans (hyperlink labels
recurse into their children). If it contains a tab, cut at the **last** tab;
the tail (stripped) is removed only when it is non-empty, at most 12
characters, and fully matches a page token — digits, roman-numeral letters
(`[ivxlcdm]+`, case-insensitive), or a single letter. Remaining tabs become
spaces. A tail that is not a page token (e.g. a word) is kept.

### equation

`img_path = resolve_image(block)` (`image_path` → `image_url` → `""`).
`latex = content.strip()`; `text` and `text_format: "latex"` are emitted
**only when latex is non-empty**. An equation with whitespace-only content
keeps its `img_path` but carries no `text` / `text_format`.

## Inline span rendering

`render(spans) -> str` concatenates the rendered spans; an empty span list
yields `""`.

- **text**: backslash-escape the markdown specials `* _ ` ~ $` in content
  (a simple conservative rule, no upstream parity claim), then apply styles.
  Escaping happens before styling, so specials inside styled text are escaped
  too.
  - Exact style sets use markdown wrappers: `{bold}` → `**x**`, `{italic}` →
    `*x*`, `{bold, italic}` → `***x***`, `{strikethrough}` → `~~x~~`.
  - Any other non-empty set uses HTML wrappers applied **innermost-first** in
    this order: `<sup>`/`<sub>` (superscript wins over subscript), `<u>`
    (underline), `<strong>` (bold), `<em>` (italic or emphasis), `<s>`
    (strikethrough).
  - Leading/trailing whitespace stays **outside** the wrappers. Empty content
    or no styles returns the (escaped) content unchanged.
- **equation_inline** → `$content$` (LaTeX is not escaped).
- **code_inline** → normalize `\r\n`, `\r`, `\n` to spaces; the backtick fence
  is one longer than the longest internal backtick run; pad one space inside
  the fence when the content starts or ends with a backtick or a space.
- **hyperlink** → `label = render(children)`; an empty label yields `""`; an
  empty url or `"."` yields the plain label; otherwise `[label](url)` with url
  escaping `\ → %5C`, space → `%20`, `( → %28`, `) → %29`, and unescaped `[` /
  `]` in the label backslash-escaped.
- An unsupported span type raises `RuntimeError`.

## Embedded HTML

`render_embedded(html)` replaces `<eq>...</eq>` (case-insensitive, DOTALL) with
`" $" + html.unescape(latex) + "$ "`, leaves `img src` untouched (the ZIP has
already materialized images to `images/...`; external URLs stay external and
the IR builder maps them to `images/<basename>` without bytes), and strips
outer whitespace. There is **no GFM conversion and no sanitization** —
`table_body` stays HTML for the IR table object.

## Fidelity contract

**REQUIRED**: structural and semantic parity with the Content List V1
vocabulary — block dispatch, field names and presence, `text_level`,
caption/footnote arrays sorted by annotation index, bbox `int(v * 1000)`
truncation, zero-based `page_idx` passthrough, bbox key omitted when absent,
ref_text grouping, list flattening, index indentation, equation
img_path/text rules, and embedded-HTML `<eq>` handling. The consumer contract
is the IR builder plus the V1 vocabulary.

**NON-GOAL**: byte-parity with upstream's markdown-escaping edge cases
(conservative backslash parity, entity protection, whitespace-marker
subtleties). Our escaping rules are pinned above and by our own fixtures; the
IR builder consumes the text verbatim.

## Provenance and license

This module is a **clean-room, original implementation** of the documented
behavior spec above. **No code is copied from MinerU or DocVortex.**

- MinerU is Apache-2.0 **WITH additional commercial terms**. Copying its
  renderer would pull those terms into LightRAG.
- DocVortex is MIT (its wheel License-Expression is
  `MIT AND Apache-2.0 AND BSD-3-Clause`).

To keep LightRAG MIT-clean and avoid the additional commercial terms, the
renderer was written from the protocol and schema facts (which are not
copyrightable); the upstream clones were consulted only to verify semantics.
Test fixtures are hand-authored schema-2.0 documents, not copied upstream test
files. The module docstring records this provenance decision.

## Accepted residues

Documented per *Consistency without transactions* (AGENTS.md). Each is harmless
in direction or heals on a later run; none loses data silently.

| Residue | Outcome | Why accepted / how it heals |
| --- | --- | --- |
| Remote-only images (`image_url`, no local bytes) | `img_path = URL`; the IR builder maps it to `images/<basename>` without bytes | The placeholder survives and the text is intact. Harmless direction; identical to legacy absolute-URL behavior. No heal needed. |
| `image_base64` ignored | Only `image_path` / `image_url` carry a usable source | The materialized ZIP clears `image_base64`, and we only consume the ZIP, where a base64-only image cannot occur. A non-materialized middle json would lose the equation image but keep the latex text. Defensive note only. |
| Unknown well-formed block type | Skipped with `logger.warning` | Forward-compat with minor upstream additions; mirrors the IR builder's unknown-type tolerance. Harmless direction (emits less, never corrupts); heals when the renderer learns the type. |
| Escaping edge-case non-parity with upstream | Our pinned rules are the contract | The IR builder consumes text verbatim; byte-parity is an explicit non-goal (see the fidelity contract). Harmless direction. |
