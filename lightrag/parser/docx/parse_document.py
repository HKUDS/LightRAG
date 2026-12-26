#!/usr/bin/env python3
"""
ABOUTME: Parses DOCX documents into text blocks using python-docx
ABOUTME: Extracts automatic numbering, splits by headings, converts tables to JSON
"""

import sys
from dataclasses import dataclass, replace

try:
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
except ImportError as exc:
    # Raise instead of sys.exit: this module is imported in-process by the
    # gunicorn/uvicorn worker, where a SystemExit would tear down the whole
    # worker rather than surfacing a normal, catchable error.
    raise ImportError(
        "python-docx not installed. Run: pip install python-docx"
    ) from exc

from lightrag.constants import MAX_HEADING_LENGTH
from lightrag.parser._markdown import (
    render_heading_line,
    strip_heading_markdown_prefix,
)
from lightrag.table_markup import dumps_json_table_body
from lightrag.utils import logger
from .numbering_resolver import NumberingResolver
from .fields import nested_field_results
from .footnotes import resolve_footnotes
from .ooxml import (
    MC_ALTERNATE_CONTENT,
    is_on,
    select_alternate_content_branch,
    sym_text,
)
from .content_controls import (
    in_bibliography,
    is_bibliography_table,
    is_hidden_inline_control,
    iter_blocks,
)
from .table_extractor import TableExtractor
from .zip_budget import DocxTableExpansionBudget
from .drawing_image_extractor import (
    DrawingExtractionContext,
    extract_alternate_content_image_text,
    extract_drawing_placeholder_from_element,
    extract_vml_image_placeholder_from_element,
)


# MAX_HEADING_LENGTH is imported from lightrag.constants above (a raw-char UI
# ceiling shared with the smart-heading synthesis path); the module-level import
# re-exports it so existing ``from ...parse_document import MAX_HEADING_LENGTH``
# call sites (e.g. tests) keep working.

# OOXML tracked-change/comment tags whose subtree must be dropped so we only
# surface the *final* revised text. w:ins / w:moveTo are kept via default
# recursion so inserted/moved-in content survives.
_SKIP_REVISION_TAGS = frozenset({"del", "moveFrom"})
_SKIP_COMMENT_TAGS = frozenset(
    {"commentRangeStart", "commentRangeEnd", "commentReference", "annotationRef"}
)
_SKIP_PARAGRAPH_TAGS = _SKIP_REVISION_TAGS | _SKIP_COMMENT_TAGS
_BODY_BLOCK_TAGS = frozenset(
    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}" + tag
    for tag in ("p", "tbl", "sectPr")
)


class DocxContentError(ValueError):
    """DOCX content violates a parsing constraint (heading/table/anchor limits).

    Raised instead of calling ``sys.exit`` so the pipeline's per-document
    ``except Exception`` handler marks just that document FAILED while the
    gunicorn/uvicorn worker process keeps running. Subclasses ``ValueError``
    (i.e. an ``Exception``, not ``BaseException``) so the existing pipeline
    handlers catch it.
    """


def format_error(title: str, details: str, solution: str) -> str:
    """
    Build a friendly, formatted error message (title / details / SOLUTION).

    Args:
        title: Error title
        details: Detailed error information
        solution: Suggested solution steps

    Returns:
        str: The formatted multi-line message.
    """
    return (
        "\n"
        + "=" * 68
        + f"\nERROR: {title}\n"
        + "=" * 68
        + f"\n\n{details}"
        + "\n\nSOLUTION:\n"
        + solution
        + "\n\n"
        + "=" * 68
        + "\n"
    )


def print_error(title: str, details: str, solution: str):
    """Print a friendly, formatted error message to stderr."""
    print(format_error(title, details, solution), file=sys.stderr)


def _diagnose_invalid_docx(file_path: str) -> tuple[str, str]:
    """Diagnose why a ``.docx`` file is not a valid OOXML/ZIP package.

    python-docx raises ``PackageNotFoundError("Package not found at '...'")``
    both when the path is missing AND when the file exists but is not a valid
    zip. By the time this runs the file has already been confirmed to exist
    (the native worker validates ``p.exists()`` first), so the real cause is a
    corrupt file or a non-DOCX payload wearing a ``.docx`` extension. Sniff the
    magic bytes to name the actual format so the error message reflects the
    real problem instead of an empty "not found".

    Returns a ``(details, solution)`` tuple for :func:`format_error`. Reads only
    the file header and never raises — any IO failure degrades to a generic
    "cannot read" diagnosis.
    """
    import zipfile

    convert_solution = (
        "  1. Open the file in Microsoft Word or WPS\n"
        '  2. Use "Save As" and choose "Word Document (*.docx)"\n'
        "  3. Re-upload the converted .docx to LightRAG"
    )

    try:
        with open(file_path, "rb") as f:
            head = f.read(8)
    except OSError as exc:
        return (
            f"The file at '{file_path}' could not be read: {exc}",
            "  1. Verify the file exists and is readable\n"
            "  2. Re-upload it to LightRAG",
        )

    if not head:
        return (
            f"The file at '{file_path}' is empty (0 bytes). The upload was "
            "likely truncated or the source file is corrupt.",
            "  1. Check the original document opens correctly\n"
            "  2. Re-upload a complete copy to LightRAG",
        )

    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        # OLE2 Compound File — the legacy binary Word 97-2003 .doc format.
        return (
            f"The file at '{file_path}' is a legacy Word 97-2003 (.doc) "
            "document saved with a .docx extension. The .doc binary format is "
            "not a ZIP/OOXML package and cannot be parsed by the native engine.",
            convert_solution,
        )

    if head.startswith(b"{\\rtf"):
        return (
            f"The file at '{file_path}' is an RTF document saved with a .docx "
            "extension. RTF is not a ZIP/OOXML package.",
            convert_solution,
        )

    if head.startswith(b"%PDF"):
        return (
            f"The file at '{file_path}' is a PDF saved with a .docx extension. "
            "It is not a ZIP/OOXML package.",
            "  1. Convert the PDF to .docx, or upload it through a PDF-capable "
            "parser engine (e.g. mineru/docling)\n"
            "  2. Re-upload to LightRAG",
        )

    stripped = head.lstrip()
    if stripped.startswith(b"<"):
        # <?xml ...>, <html ...>, or Word 2003 "<w:wordDocument>" flat XML.
        return (
            f"The file at '{file_path}' is an HTML or XML document saved with a "
            ".docx extension, not a ZIP/OOXML package.",
            convert_solution,
        )

    if head.startswith(b"PK\x03\x04") and not zipfile.is_zipfile(file_path):
        # Has the ZIP local-file-header magic but the archive is unreadable.
        return (
            f"The file at '{file_path}' starts like a ZIP archive but is "
            "truncated or corrupt, so it cannot be opened as a DOCX package.",
            "  1. Check the original document opens correctly\n"
            "  2. Re-upload a complete, uncorrupted copy to LightRAG",
        )

    return (
        f"The file at '{file_path}' is not a valid DOCX (ZIP/OOXML) package. "
        "It is either corrupt or a different file format saved with a .docx "
        "extension.",
        convert_solution,
    )


def truncate_heading(heading_text: str, para_id: str = None) -> str:
    """
    Truncate heading if it exceeds MAX_HEADING_LENGTH.

    Args:
        heading_text: The heading text to check
        para_id: Optional paragraph ID for warning message

    Returns:
        str: Original heading if within limit, truncated heading with "..." if too long
    """
    if len(heading_text) > MAX_HEADING_LENGTH:
        truncated = heading_text[: MAX_HEADING_LENGTH - 3] + "..."
        location = f" (para_id: {para_id})" if para_id else ""
        print(
            f"Warning: Heading truncated (length {len(heading_text)} > max {MAX_HEADING_LENGTH}){location}: "
            f'"{truncated}"',
            file=sys.stderr,
        )
        return truncated
    return heading_text


def validate_heading_length(heading_text: str, para_id: str):
    """
    Validate that heading length does not exceed MAX_HEADING_LENGTH.

    Args:
        heading_text: The heading text to validate
        para_id: The paragraph ID for error reporting

    Raises:
        DocxContentError: if heading exceeds maximum length
    """
    if len(heading_text) > MAX_HEADING_LENGTH:
        preview = (
            heading_text[:100] + "..." if len(heading_text) > 100 else heading_text
        )
        raise DocxContentError(
            format_error(
                f"Heading too long ({len(heading_text)} characters, max {MAX_HEADING_LENGTH})",
                f"The following heading exceeds the maximum allowed length:\n\n{preview}\n\n"
                f"Location(para_id): {para_id}\n"
                f"Actual length: {len(heading_text)} characters",
                "  1. Open the document in Microsoft Word\n"
                f"  2. Shorten this heading to {MAX_HEADING_LENGTH} characters or less\n"
                "  3. Re-upload it to LightRAG",
            )
        )


def find_first_valid_para_id(para_ids: list) -> str | None:
    """
    Find the first valid paraId in a 2D array of paraIds.

    Args:
        para_ids: 2D list of paraIds from table cells

    Returns:
        First non-None paraId found, or None when every cell lacks a paraId.
        Callers must tolerate ``None`` and treat it as a tracking gap rather
        than a fatal error (legacy / non-Word docx authors omit ``w14:paraId``
        attributes and we want to keep parsing).
    """
    for row in para_ids:
        for para_id in row:
            if para_id:
                return para_id
    return None


def find_last_valid_para_id(para_ids: list) -> str | None:
    """
    Find the last valid paraId in a 2D array of paraIds.

    Returns the last non-None paraId, falling back to the first valid one
    when reverse-iteration does not yield anything (single-paraId tables),
    and finally ``None`` when every cell lacks a paraId.
    """
    for row in reversed(para_ids):
        for para_id in reversed(row):
            if para_id:
                return para_id

    return find_first_valid_para_id(para_ids)


def _table_has_any_paraid(para_ids: list) -> bool:
    """True when at least one cell in the 2D paraId grid carries an id."""
    return find_first_valid_para_id(para_ids) is not None


def extract_para_id(para_element) -> str:
    """
    Extract w14:paraId attribute from paragraph element.

    Args:
        para_element: lxml paragraph element

    Returns:
        8-character hex paraId, or ``None`` when the paragraph carries no
        ``w14:paraId`` attribute (legacy / non-Word docx authors). Callers
        propagate the ``None`` upward — the LightRAG adapter counts these
        and surfaces a single warning per document.
    """
    return para_element.get(
        "{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
    )


def parse_styles_outline_levels(docx_path: str) -> dict:
    """
    Parse styles.xml to extract outlineLvl definitions for each style,
    following style inheritance chain (basedOn).

    Args:
        docx_path: Path to DOCX file

    Returns:
        dict: styleId -> outlineLvl (0-8 for headings, 9 for body text)
    """
    import zipfile

    try:
        from defusedxml import ElementTree as ET
    except ImportError:
        from xml.etree import ElementTree as ET

    styles_outline = {}  # styleId -> outlineLvl (directly defined)
    style_based_on = {}  # styleId -> parent styleId

    try:
        with zipfile.ZipFile(docx_path, "r") as zf:
            if "word/styles.xml" not in zf.namelist():
                return styles_outline

            tree = ET.parse(zf.open("word/styles.xml"))
            root = tree.getroot()

            ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

            # First pass: collect outlineLvl and basedOn for all styles
            for style in root.findall(f".//{{{ns}}}style"):
                style_id = style.get(f"{{{ns}}}styleId")
                if not style_id:
                    continue

                # Check for basedOn (style inheritance)
                based_on = style.find(f"{{{ns}}}basedOn")
                if based_on is not None:
                    parent_id = based_on.get(f"{{{ns}}}val")
                    if parent_id:
                        style_based_on[style_id] = parent_id

                # Check for outlineLvl in style's pPr
                pPr = style.find(f"{{{ns}}}pPr")
                if pPr is not None:
                    outline_lvl_elem = pPr.find(f"{{{ns}}}outlineLvl")
                    if outline_lvl_elem is not None:
                        level = int(outline_lvl_elem.get(f"{{{ns}}}val"))
                        styles_outline[style_id] = level

            # Second pass: resolve inheritance chain for styles without direct outlineLvl
            def get_outline_level(style_id: str, visited: set = None) -> int:
                if visited is None:
                    visited = set()
                if style_id in visited:
                    return None  # Prevent circular references
                visited.add(style_id)

                # If this style directly defines outlineLvl, return it
                if style_id in styles_outline:
                    return styles_outline[style_id]

                # Otherwise check parent style
                if style_id in style_based_on:
                    parent_id = style_based_on[style_id]
                    return get_outline_level(parent_id, visited)

                return None

            # Fill in missing outlineLvl from inheritance chain
            all_style_ids = set(styles_outline.keys()) | set(style_based_on.keys())
            for style_id in all_style_ids:
                if style_id not in styles_outline:
                    level = get_outline_level(style_id)
                    if level is not None:
                        styles_outline[style_id] = level
    except Exception:
        # Silently ignore parsing errors
        pass

    return styles_outline


def get_heading_level(para_element, styles_outline_map: dict) -> int:
    """
    Get heading level from paragraph, checking both direct format and style.

    Priority: paragraph outlineLvl > style outlineLvl

    Args:
        para_element: lxml paragraph element
        styles_outline_map: dict of styleId -> outlineLvl from styles.xml

    Returns:
        int: 0-8 for heading levels (0=level 1, 1=level 2, etc.), None for non-heading
    """
    # 1. Check paragraph direct format
    pPr = para_element.find(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr"
    )
    if pPr is not None:
        outline_elem = pPr.find(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}outlineLvl"
        )
        if outline_elem is not None:
            level = int(
                outline_elem.get(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
                )
            )
            # Only 0-8 are true heading levels (9 is body text)
            if level < 9:
                return level
            else:
                return None  # Level 9 is body text

    # 2. Check style definition's outlineLvl
    if pPr is not None:
        pStyle_elem = pPr.find(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pStyle"
        )
        if pStyle_elem is not None:
            style_id = pStyle_elem.get(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
            )
            if style_id and style_id in styles_outline_map:
                level = styles_outline_map[style_id]
                if level < 9:
                    return level
                else:
                    return None

    return None


def extract_text_from_run(
    run,
    ns: dict,
    drawing_context: DrawingExtractionContext = None,
    footnotes: dict | None = None,
) -> str:
    """
    Extract text from a run element, preserving superscript/subscript with markup.

    Converts Word formatting to HTML-like tags:
    - Superscript: <sup>text</sup>
    - Subscript: <sub>text</sub>
    - Normal text: unchanged

    Args:
        run: lxml run element (w:r)
        ns: XML namespace dictionary

    Returns:
        Text string with <sup>/<sub> markup for formatted portions
    """
    text = ""

    # Check for vertAlign in rPr (superscript/subscript)
    vert_align = None
    rPr = run.find("w:rPr", ns)
    if rPr is not None:
        vert_elem = rPr.find("w:vertAlign", ns)
        if vert_elem is not None:
            vert_align = vert_elem.get(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
            )

    # Extract text content from run children
    for child in run:
        tag = child.tag.split("}")[-1]  # Remove namespace
        if tag == "t" and child.text:
            text += child.text
        elif tag == "footnoteReference" and footnotes and child in footnotes:
            # NUL cannot occur in XML. Delimit only notes the visible run walk
            # actually reaches, including those nested inside inline controls.
            text += f"\0{footnotes[child]}\0"
        elif tag in ("tab", "ptab"):
            # w:ptab is an absolute position tab, e.g. the one that moves a
            # footer's page number to the right margin.
            text += "\t"
        elif tag in ("br", "cr"):
            # Handle line breaks - textWrapping or no type = soft line break.
            # A w:cr (carriage return) has no type and breaks the line too.
            br_type = child.get(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"
            )
            if br_type in (None, "textWrapping"):
                text += "\n"
            # Skip page and column breaks (layout elements)
        elif tag == "noBreakHyphen":
            # A hyphen Word keeps on one line with its neighbours (COVID-19);
            # written as a plain hyphen so the word reads as typed.
            text += "-"
        elif tag == "sym":
            # A character from Insert Symbol (± in the Symbol font).
            text += sym_text(child)
        elif tag == "drawing":
            text += extract_drawing_placeholder_from_element(
                child,
                context=drawing_context,
                include_extended_attrs=True,
            )
        elif tag in ("pict", "object"):
            text += extract_vml_image_placeholder_from_element(
                child,
                context=drawing_context,
                include_extended_attrs=True,
            )
        elif tag == "AlternateContent":
            # Word's wrapper around a shape, text box or group; only an
            # image inside it yields a placeholder.
            text += extract_alternate_content_image_text(
                child,
                context=drawing_context,
                include_extended_attrs=True,
            )
        elif tag == "ruby":
            # A phonetic guide (ruby): w:rubyBase holds the word, read like
            # paragraph content; w:rt, the reading printed above it, is left
            # out, as the legacy extractor does.
            base = child.find("w:rubyBase", ns)
            if base is not None:
                text += extract_paragraph_content(
                    base, ns, drawing_context=drawing_context, footnotes=footnotes
                )

    # Word often superscripts the reference alone. Its formatting must not
    # leave an empty <sup> in the heading when the note moves below it.
    if vert_align and "\0" in text and not any(text.split("\0")[::2]):
        return text

    # Apply superscript/subscript markup if needed
    if text and vert_align == "superscript":
        return f"<sup>{text}</sup>"
    elif text and vert_align == "subscript":
        return f"<sub>{text}</sub>"

    return text


def extract_paragraph_content(
    element,
    ns,
    drawing_context: DrawingExtractionContext = None,
    footnotes: dict | None = None,
) -> str:
    """
    Extract text and equations from a paragraph element in document order.

    Handles w:r (text runs), m:oMath (inline equations), and m:oMathPara
    (block equations). Recurses into container elements (e.g., w:hyperlink,
    w:ins, w:sdt, w:fldSimple, w:smartTag) to avoid dropping content, except
    a content control still showing its placeholder (see content_controls).

    Args:
        element: lxml paragraph element (w:p)
        ns: XML namespace dictionary

    Returns:
        Text string with equations wrapped in <equation> tags
    """
    parts = []
    # A nested field's result inside another field's code is not shown.
    hidden = nested_field_results(element)

    def append_from(node) -> None:
        if not isinstance(node.tag, str):
            return
        tag = node.tag.split("}")[-1]
        # Drop tracked-change deletions (w:del/w:moveFrom) and comment markers
        # (w:commentRangeStart/End, w:commentReference, w:annotationRef) so the
        # output only contains the final revised text without annotation glyphs.
        if (
            tag in _SKIP_PARAGRAPH_TAGS
            or is_hidden_inline_control(node)
            or node in hidden
        ):
            return
        if tag == "r":
            parts.append(
                extract_text_from_run(
                    node, ns, drawing_context=drawing_context, footnotes=footnotes
                )
            )
            return
        if tag == "oMath":
            from .omml import convert_omml_to_latex

            latex = convert_omml_to_latex(node)
            if latex:
                parts.append(f"<equation>{latex}</equation>")
            return
        if node.tag == MC_ALTERNATE_CONTENT:
            branch = select_alternate_content_branch(node)
            if branch is not None:
                for child in branch:
                    append_from(child)
            return
        for child in node:
            append_from(child)

    for child in element:
        append_from(child)

    return "".join(parts)


def _is_table_empty(rows: list) -> bool:
    """Return True iff every cell in ``rows`` is whitespace-only."""
    return all(not (cell or "").strip() for row in rows for cell in row)


def _collect_table_headers(paragraphs: list) -> list:
    """Collect per-table cross-page header rows from ``is_table`` paragraphs.

    The returned list is aligned 1:1 with the order of ``<table>`` placeholder
    tags emitted into the block's content; entries are either the list of
    header rows captured from ``w:tblHeader`` or ``None`` when the table has
    no cross-page repeating header.
    """
    return [p.get("_table_header") for p in paragraphs if p.get("is_table")]


def _build_unsplit_block(
    heading: str,
    paragraphs: list,
    parent_headings: list,
    level: int,
    is_title_block: bool = False,
    is_references: bool = False,
) -> dict:
    """Build a single block from paragraphs without size-based splitting."""
    last_para = paragraphs[-1]
    block = {
        "uuid": paragraphs[0]["para_id"],
        "uuid_end": last_para.get("para_id_end") or last_para.get("para_id"),
        "heading": heading,
        "content": "\n".join(p["text"] for p in paragraphs),
        "type": "text",
        "parent_headings": parent_headings,
        "level": level,
    }
    if is_title_block:
        block["is_title_block"] = True
    if is_references:
        block["session_type"] = "references"
    table_headers = _collect_table_headers(paragraphs)
    if table_headers:
        block["table_headers"] = table_headers
    return block


def _flush_current_block(
    blocks: list,
    heading: str,
    paragraphs: list,
    parent_headings: list,
    level: int,
    is_title_block: bool = False,
    is_references: bool = False,
) -> None:
    """Flush accumulated paragraphs into a single heading-scoped block.

    The native parser performs only heading-driven structural splitting; block
    sizing (long-block anchor splitting, table row splitting, small-block
    merging) is the downstream paragraph-semantic chunker's responsibility.
    """
    if not paragraphs:
        return

    blocks.append(
        _build_unsplit_block(
            heading, paragraphs, parent_headings, level, is_title_block, is_references
        )
    )


@dataclass
class ParagraphRecord:
    """Engine-neutral snapshot of one body element (pass1).

    The single read pass emits these; the assembly passes (legacy or smart)
    consume them. Records hold only normalized feature fields — never lxml
    node references — and are transient inside ``extract_docx_blocks``: they
    are not persisted and never enter the IR.

    The ``kind`` values ``empty_para`` / ``empty_table`` / ``section_break``
    exist so the smart pass can see document-shape evidence (blank-line and
    section boundaries) that the legacy assembler simply skips.
    """

    kind: str  # "para" | "table" | "empty_para" | "empty_table" | "section_break"
    # --- fields the legacy (smart-off) assembler consumes -------------------
    text: str = ""  # para: post-policy label+text; table: "<table>…</table>"
    para_id: str | None = None
    para_id_end: str | None = None  # table only
    outline_level: int | None = None  # post-policy, 0-based
    demoted_body_text: str | None = None  # oversize soft-break remainder
    footnote_parts: list[str] | None = None  # alternating source text and notes
    table_header_rows: list | None = None
    ends_section: bool = False  # paragraph-level w:pPr/w:sectPr
    # Inside a bibliography content control: the assemblers give such records
    # their own block, marked session_type="references" (drop_references).
    in_references: bool = False
    # --- smart-heading features (populated only when smart is enabled) ------
    full_text_raw: str | None = None  # pre-policy label+text (keeps "\n")
    label: str = ""  # auto-numbering label, if any
    numbering_format: str | None = None  # OOXML provenance; disambiguates ii/xx
    # Alternate rendering for smart heading detection (_smart_heading_view).
    # None when the resolver uses Word's label for both views.
    shadow_label: str | None = None
    # (abstractNumId, level) when shadow_label is a Hangul letter label read
    # as lowerLetter (NumberingResolver.last_letter_shadow_source).
    letter_shadow_source: tuple[str, int] | None = None
    # (list, level) of a numbered paragraph's own list level, and
    # whether shadow_label is a compound shadow (NumberingResolver
    # .last_list_level / .last_shadow_is_compound).
    list_level: tuple[str, int] | None = None
    compound_shadow: bool = False
    # The shadow without the compound one (.last_plain_shadow_label).
    plain_shadow_label: str | None = None
    outline_level_raw: int | None = None  # pre-policy outline level
    style_id: str | None = None
    font_size_pt: float | None = None  # char-weighted dominant (0.5pt grid)
    # Visible source-text char count (w:t only; excludes auto-numbering labels
    # and <sup>/<equation>/<drawing>/<table> placeholder markup). Feeds FS_base
    # char weighting so generated text cannot skew the body-size mode.
    # None means "not computed" (smart-off / manually built records).
    visible_char_count: int | None = None
    first_line_font_size_pt: float | None = None  # before first soft break
    all_bold: bool = False
    alignment: str | None = None  # resolved w:jc or None
    # Net leading whitespace of the first line in CJK em (trailing subtracted).
    # ``text`` above is already stripped, so this is the ONLY place the padding
    # survives — it is what separates a genuinely centered title from a
    # space-padded 落款 that merely carries w:jc=center
    # (guardrails.is_visually_centered).
    leading_pad_em: float = 0.0
    page_break_before: bool = False  # w:pPr/w:pageBreakBefore only
    has_page_break_run: bool = False  # w:br type="page" run inside this para
    has_leading_page_break_run: bool = False  # page-break run before any text
    has_nonleading_page_break_run: bool = False  # page-break run AFTER text
    is_toc_field: bool = False  # TOC field instruction inside the paragraph
    is_toc_link: bool = False  # hyperlink to a _Toc bookmark
    size_trace_failed: bool = False  # font-size cascade found nothing (CB5)
    # Table only (smart-only): per-row PHYSICAL cells as
    # (text, effective_size_pt, has_outline) tuples — one entry per w:tc, so a
    # gridSpan-merged full-width row is ONE cell. Feeds the title-block
    # table channel; None when smart is off.
    table_cell_features: list | None = None
    table_title_cells: list[str] | None = None  # cover text with footnotes


def _read_document_records(
    doc,
    resolver: NumberingResolver,
    styles_outline: dict,
    drawing_context: DrawingExtractionContext,
    parse_warnings: dict | None,
    *,
    style_attributes=None,
) -> list:
    """Single read pass over the document body (pass1 read step).

    Shared by BOTH assembly modes, and physically unrepeatable: the numbering
    resolver is stateful and the drawing/table extractors export asset bytes,
    so this pass must run exactly once per parse. Every resolver/extractor
    side effect below keeps the exact order and trigger conditions of the
    pre-split loop (characterization-locked):

    - empty paragraphs never call ``resolver.get_label`` (a numbered empty
      paragraph must not advance counters) and never check the paragraph-level
      sectPr;
    - tables reset numbering tracking before extraction, again when skipped
      as empty, and after emission;
    - the oversize-heading policy (soft-break split / body demotion) applies
      here so its warning counters and stderr notices fire per document order.

    ``style_attributes`` (a ``smart_heading.features.StyleAttributes``) turns
    on collection of the smart-only physical features; ``None`` skips them.
    """
    records: list[ParagraphRecord] = []
    table_expansion_budget = DocxTableExpansionBudget()
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    }
    if style_attributes is not None:
        from lightrag.parser.docx.smart_heading.features import (
            extract_paragraph_physical_features,
            first_line_size_half_points,
            half_points_to_pt,
        )

    from docx.table import Table

    footnotes = resolve_footnotes(
        doc,
        lambda p: extract_paragraph_content(p, ns),
        lambda tbl: TableExtractor.extract_with_metadata(
            Table(tbl, doc), expansion_budget=table_expansion_budget
        )["rows"],
        parse_warnings=parse_warnings,
    )
    body = doc._element.body

    # Blocks inside content controls and custom XML markup count like direct
    # ones, except a table of contents or placeholder control (see
    # content_controls). The records of a block inside a bibliography control
    # are marked once the next block starts (the branches below ``continue``).
    references_from = None
    for element in iter_blocks(body, _BODY_BLOCK_TAGS):
        _mark_references(records, references_from)
        is_references = in_bibliography(element) or (
            element.tag.endswith("}tbl") and is_bibliography_table(element)
        )
        references_from = len(records) if is_references else None
        tag = element.tag.split("}")[-1]  # Remove namespace

        if tag == "sectPr":  # Document-level section break
            resolver.reset_tracking_state()
            records.append(ParagraphRecord(kind="section_break"))
            continue

        if tag == "p":  # Paragraph
            para_text = extract_paragraph_content(
                element,
                ns,
                drawing_context=drawing_context,
                footnotes=footnotes,
            )
            parts = None
            if "\0" in para_text:
                parts = para_text.split("\0")
                para_text = "".join(parts[::2])
            para_text = para_text.strip()
            if not para_text and not parts:
                # A blank line still carries page/section-boundary evidence
                # the smart title-block pass reads (page breaks often live on
                # empty paragraphs). No visible text, so any w:br page here
                # is a LEADING break (never nonleading).
                rec = ParagraphRecord(kind="empty_para")
                w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
                for br in element.iter(f"{w_ns}br"):
                    if br.get(f"{w_ns}type") == "page":
                        rec.has_page_break_run = True
                        rec.has_leading_page_break_run = True
                        break
                pPr = element.find(f"{w_ns}pPr")
                if pPr is not None:
                    pbb = pPr.find(f"{w_ns}pageBreakBefore")
                    if pbb is not None and is_on(pbb):
                        rec.page_break_before = True
                    if pPr.find(f"{w_ns}sectPr") is not None:
                        # Section boundary on a blank paragraph: same
                        # numbering-reset semantics as a non-empty one.
                        resolver.reset_tracking_state()
                        rec.ends_section = True
                records.append(rec)
                continue

            # Get numbering label using our resolver
            label = resolver.get_label(element)
            full_text = f"{label} {para_text}".strip() if label else para_text

            outline_level = (
                get_heading_level(element, styles_outline) if para_text else None
            )
            outline_level_raw = outline_level
            full_text_raw = full_text

            # A "heading" longer than MAX_HEADING_LENGTH is not a real heading.
            # The common cause (WPS/Word): the author set an outline level on a
            # paragraph but typed the body with soft line breaks (Shift+Enter →
            # <w:br/> → '\n') instead of starting a new paragraph, so heading
            # text + body live in one <w:p>. Split at the first soft break: the
            # first line stays the heading, the remainder becomes body text. If
            # there is no usable soft break (a genuine single-line over-long
            # heading), demote the whole paragraph to body text. Either way we
            # avoid crashing via validate_heading_length() and never drop content.
            demoted_body_text = None
            if outline_level is not None and len(full_text) > MAX_HEADING_LENGTH:
                head, sep, rest = full_text.partition("\n")
                if sep and len(head) <= MAX_HEADING_LENGTH:
                    full_text = head
                    demoted_body_text = rest.strip() or None
                    if parse_warnings is not None:
                        parse_warnings["heading_softbreak_split_count"] = (
                            parse_warnings.get("heading_softbreak_split_count", 0) + 1
                        )
                    print(
                        f"Warning: heading paragraph exceeded {MAX_HEADING_LENGTH} "
                        "chars; split at soft line break — kept first line as "
                        "heading, rest as body.",
                        file=sys.stderr,
                    )
                else:
                    outline_level = None
                    if parse_warnings is not None:
                        parse_warnings["demoted_oversize_heading_count"] = (
                            parse_warnings.get("demoted_oversize_heading_count", 0) + 1
                        )
                    print(
                        f"Warning: paragraph has outline level but is "
                        f"{len(full_text)} chars (> {MAX_HEADING_LENGTH}); treating "
                        "as body text, not a heading.",
                        file=sys.stderr,
                    )

            para_id = extract_para_id(element)
            if parse_warnings is not None and not para_id:
                parse_warnings["missing_paraid_count"] = (
                    parse_warnings.get("missing_paraid_count", 0) + 1
                )

            rec = ParagraphRecord(
                kind="para",
                text=full_text,
                para_id=para_id,
                outline_level=outline_level,
                demoted_body_text=demoted_body_text,
                footnote_parts=parts,
                label=label or "",
            )

            if style_attributes is not None:
                phys = extract_paragraph_physical_features(element, style_attributes)
                rec.full_text_raw = full_text_raw
                rec.numbering_format = resolver.last_label_format
                rec.shadow_label = resolver.last_shadow_label
                rec.letter_shadow_source = resolver.last_letter_shadow_source
                rec.list_level = resolver.last_list_level
                rec.compound_shadow = resolver.last_shadow_is_compound
                rec.plain_shadow_label = resolver.last_plain_shadow_label
                rec.outline_level_raw = outline_level_raw
                rec.style_id = phys.style_id
                rec.font_size_pt = phys.font_size_pt
                rec.visible_char_count = phys.visible_char_count
                rec.first_line_font_size_pt = half_points_to_pt(
                    first_line_size_half_points(phys.run_features)
                )
                rec.all_bold = phys.all_bold
                rec.alignment = phys.alignment
                rec.leading_pad_em = phys.leading_pad_em
                rec.page_break_before = phys.page_break_before
                rec.has_page_break_run = phys.has_page_break_run
                rec.has_leading_page_break_run = phys.has_leading_page_break_run
                rec.has_nonleading_page_break_run = phys.has_nonleading_page_break_run
                rec.is_toc_field = phys.is_toc_field
                rec.is_toc_link = phys.is_toc_link
                rec.size_trace_failed = phys.size_trace_failed

            # Check for paragraph-level section break (after processing paragraph)
            # sectPr in pPr means this paragraph ends a section
            pPr = element.find(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr"
            )
            if pPr is not None:
                sectPr = pPr.find(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}sectPr"
                )
                if sectPr is not None:
                    # Section break after this paragraph - reset tracking
                    resolver.reset_tracking_state()
                    rec.ends_section = True

            records.append(rec)

        elif tag == "tbl":  # Table
            # Reset numbering tracking before table (table start boundary)
            resolver.reset_tracking_state()

            # Directly create Table object from XML element to avoid index mismatch
            # (doc.tables may have different order due to nested tables)
            table = Table(element, doc)
            table_metadata = TableExtractor.extract_with_metadata(
                table,
                numbering_resolver=resolver,
                drawing_context=drawing_context,
                style_attributes=style_attributes,
                styles_outline=styles_outline,
                expansion_budget=table_expansion_budget,
                footnotes=footnotes,
            )

            table_rows = table_metadata["rows"]
            para_ids = table_metadata["para_ids"]
            para_ids_end = table_metadata["para_ids_end"]  # Last paraId in each cell
            header_indices = table_metadata["header_indices"]

            # Skip tables whose every cell is whitespace-only — otherwise an
            # empty `<table>[[""]]</table>` placeholder would leak into block
            # content and a useless IRTable would appear in tables.json.
            if _is_table_empty(table_rows):
                resolver.reset_tracking_state()
                records.append(ParagraphRecord(kind="empty_table"))
                continue

            # Count tables whose cells carry no w14:paraId. Legacy / non-Word
            # docx authors omit these attributes; we no longer fail-fast, but
            # the adapter surfaces a single warning so the user knows the edit
            # range hints will be missing for these tables.
            if parse_warnings is not None and not _table_has_any_paraid(para_ids):
                parse_warnings["missing_paraid_count"] = (
                    parse_warnings.get("missing_paraid_count", 0) + 1
                )

            # Convert table to JSON. The shared encoder keeps a cell holding
            # the text "</table>" from ending the <table> tag that the IR
            # builder later matches non-greedily.
            table_json = dumps_json_table_body(table_rows)

            # Extract cross-page repeating header rows (w:tblHeader) once per
            # table so we can surface them to the sidecar via the block-level
            # ``table_headers`` list.
            header_rows = []
            if header_indices:
                header_rows = [
                    table_rows[idx] for idx in header_indices if idx < len(table_rows)
                ]
            header_rows_or_none = header_rows if header_rows else None

            # Emit the whole table as a single <table> placeholder. Token-based
            # table row splitting is the downstream chunker's responsibility.
            # Use first valid paraId from table, and last valid paraId (from
            # para_ids_end) for uuid_end.
            records.append(
                ParagraphRecord(
                    kind="table",
                    text=f"<table>{table_json}</table>",
                    para_id=find_first_valid_para_id(para_ids),
                    para_id_end=find_last_valid_para_id(para_ids_end),
                    table_header_rows=header_rows_or_none,
                    table_cell_features=table_metadata.get("cell_features"),
                    table_title_cells=table_metadata.get("title_cells"),
                )
            )

            # Reset numbering tracking after table (table end boundary)
            resolver.reset_tracking_state()

    _mark_references(records, references_from)
    return records


def _mark_references(records: list, start: int | None) -> None:
    """Mark the records from ``start`` on as bibliography content."""
    if start is not None:
        for rec in records[start:]:
            rec.in_references = True


def _render_footnotes(rec: ParagraphRecord, heading: bool) -> ParagraphRecord:
    """Keep notes inline in body text and below headings, after classification."""
    parts = rec.footnote_parts
    if not parts:
        return rec
    if not heading:
        text = "".join(parts).strip()
        if rec.label:
            text = f"{rec.label} {text}"
        return replace(rec, text=text, full_text_raw=text, demoted_body_text=None)

    # Only a break in source text can split the heading. Notes can contain
    # their own line breaks, and references after the split stay in place.
    tail = []
    leading = True
    for i, part in enumerate(parts):
        if i % 2:
            tail.append(part.strip())
        elif rec.demoted_body_text:
            if leading:
                part = part.lstrip()
                leading = not part
            if "\n" in part:
                tail.append((part.partition("\n")[2] + "".join(parts[i + 1 :])).strip())
                break
    return replace(rec, demoted_body_text="\n".join(tail) or None)


def _assemble_blocks_legacy(
    records: list,
    parse_warnings: dict | None,
    parse_metadata: dict | None,
) -> list:
    """Assemble blocks from records exactly as the pre-split loop did.

    This is the smart-off (baseline) assembly step: the block-building half of
    the original single loop, moved verbatim with lxml locals replaced by
    record fields. Behavior is characterization-locked — do not "improve" it.
    """
    blocks = []
    current_heading = "Preface/Uncategorized"
    current_heading_level = 1  # Default level for "Preface/Uncategorized"
    current_heading_stack = {}  # {level: heading_text} - Use dict to correctly track heading hierarchy
    current_parent_headings = []  # Parent headings for current block
    current_paragraphs = []  # Track paragraphs with metadata for splitting
    current_is_references = False
    first_heading_recorded = (
        False  # Track whether the document's first heading has been captured
    )

    for rec in records:
        if rec.kind in ("empty_para", "empty_table", "section_break"):
            continue

        # Bibliography content gets its own block (session_type="references"),
        # keeping the current heading when the bibliography brings none.
        if rec.in_references != current_is_references:
            _flush_current_block(
                blocks,
                current_heading,
                current_paragraphs,
                current_parent_headings,
                current_heading_level,
                is_references=current_is_references,
            )
            current_paragraphs = []
            current_is_references = rec.in_references

        if rec.kind == "table":
            current_paragraphs.append(
                {
                    "text": rec.text,
                    "para_id": rec.para_id,
                    "para_id_end": rec.para_id_end,  # Store end paraId for uuid_end calculation
                    "is_table": True,
                    "_table_header": rec.table_header_rows,
                }
            )
            continue

        # rec.kind == "para"
        rec = _render_footnotes(rec, rec.outline_level is not None)
        if rec.outline_level is not None:
            # This is a heading (outline level 0-8)
            # Convert 0-based to 1-based level
            level = rec.outline_level + 1
            heading_para_id = rec.para_id

            # Validate heading length
            validate_heading_length(rec.text, heading_para_id)

            # Truncate heading if needed before storing
            truncated_text = truncate_heading(rec.text, heading_para_id)
            clean_heading_text = strip_heading_markdown_prefix(truncated_text)

            # Record the document's first heading (any level) for meta.doc_title.
            if not first_heading_recorded:
                if parse_metadata is not None:
                    parse_metadata["first_heading"] = clean_heading_text
                first_heading_recorded = True

            # Every recognized heading starts its own block. Always flush the
            # accumulated paragraphs so a heading with no body becomes a
            # standalone block whose content is just the heading text,
            # instead of being folded into the next heading's block.
            if current_paragraphs:
                _flush_current_block(
                    blocks,
                    current_heading,
                    current_paragraphs,
                    current_parent_headings,
                    current_heading_level,
                    is_references=current_is_references,
                )

                # Reset for new block
                current_paragraphs = []

            # Add heading to current_paragraphs. The content line gets
            # a markdown ``#`` prefix (capped at 6) via
            # render_heading_line; ``clean_heading_text`` is kept
            # for the heading field / stack / parent_headings below.
            current_paragraphs.append(
                {
                    "text": render_heading_line(level, truncated_text),
                    "para_id": heading_para_id,
                    "is_table": False,
                }
            )

            # Update current_heading and parent_headings for the FIRST heading in a block
            # (when current_paragraphs just had this heading added as its first element)
            if len(current_paragraphs) == 1:
                current_heading = clean_heading_text
                current_heading_level = level  # Only set level when setting heading
                # Parent headings = all headings from levels strictly less than current level
                # Sort by level to maintain hierarchy order
                current_parent_headings = [
                    current_heading_stack[lvl]
                    for lvl in sorted(current_heading_stack.keys())
                    if lvl < level
                ]

            # Update heading stack: remove current level and all lower levels, then add current
            current_heading_stack = {
                k: v for k, v in current_heading_stack.items() if k < level
            }
            current_heading_stack[level] = clean_heading_text

            # Carry the body text that followed a soft break in an over-long
            # heading paragraph as a regular body paragraph in the same block.
            if rec.demoted_body_text:
                current_paragraphs.append(
                    {
                        "text": rec.demoted_body_text,
                        "para_id": heading_para_id,
                        "is_table": False,
                    }
                )
        else:
            # Regular paragraph content
            current_paragraphs.append(
                {"text": rec.text, "para_id": rec.para_id, "is_table": False}
            )

    # Save final block
    _flush_current_block(
        blocks,
        current_heading,
        current_paragraphs,
        current_parent_headings,
        current_heading_level,
        is_references=current_is_references,
    )

    return blocks


def extract_docx_blocks(
    file_path: str,
    drawing_context: DrawingExtractionContext = None,
    parse_warnings: dict | None = None,
    parse_metadata: dict | None = None,
    *,
    smart_heading_runtime=None,
) -> list:
    """
    Extract heading-scoped text blocks from a DOCX file.

    Uses python-docx with a custom numbering resolver to:
    1. Capture automatic numbering (list labels)
    2. Split the document into one block per heading (structural splitting)
    3. Convert tables to JSON (2D array) and emit them as <table> placeholders
    4. Preserve superscript/subscript formatting with <sup>/<sub> markup

    Block sizing — long-block anchor splitting, table row splitting, and
    small-block merging — is intentionally NOT done here; it is the downstream
    paragraph-semantic chunker's responsibility. Blocks emitted here may
    therefore be arbitrarily large.

    Structured as a single read pass (``_read_document_records``) shared by
    both assembly modes, then a mode-specific assembly step; smart-off runs
    ``_assemble_blocks_legacy`` whose output is characterization-locked to the
    pre-split behavior.

    Args:
        file_path: Path to the DOCX file
        parse_warnings: Optional out-dict that this function mutates with
            non-fatal warnings observed during parsing. Currently used for
            ``missing_paraid_count`` — incremented once per body-level
            paragraph (heading or text) that lacks a ``w14:paraId`` and once
            per table whose every cell lacks one. Callers (the LightRAG
            adapter / debug CLI) read this to surface a one-line warning per
            document instead of crashing.
        parse_metadata: Optional out-dict that this function mutates with
            document-level metadata derived during parsing. Currently used
            for ``first_heading`` — the text of the first heading encountered
            in document order (regardless of level). Used by the LightRAG
            adapter to populate ``meta.doc_title`` in ``.blocks.jsonl``.
        smart_heading_runtime: Optional ``NativeExtractRuntime``. When its
            engine params enable ``smart_heading``, the read pass collects the
            physical features the smart algorithm consumes. (The smart
            assembly itself lands with the algorithm commits; until then the
            output is identical to baseline.)

    Returns:
        List of block dictionaries with heading, content, type, and metadata
    """
    try:
        doc = Document(file_path)
    except PackageNotFoundError as exc:
        # python-docx surfaces a misleading "Package not found at '...'" for any
        # file it cannot open as a ZIP/OOXML package — including files that
        # exist but are corrupt or a different format wearing a .docx extension.
        # Diagnose the real cause from the magic bytes and raise a DocxContentError
        # (a ValueError) so the pipeline's per-document handler marks just this
        # document FAILED with an accurate, actionable message.
        details, solution = _diagnose_invalid_docx(file_path)
        raise DocxContentError(
            format_error("File is not a valid DOCX document", details, solution)
        ) from exc
    resolver = NumberingResolver(file_path, warnings=parse_warnings)
    styles_outline = parse_styles_outline_levels(file_path)

    smart_enabled = bool(
        smart_heading_runtime is not None
        and getattr(smart_heading_runtime, "engine_params", None)
        and smart_heading_runtime.engine_params.get("smart_heading")
    )

    style_attributes = None
    if smart_enabled:
        # Function-local import: the smart-off path must stay free of the
        # smart_heading package (and its optional spaCy dependency).
        from lightrag.parser.docx.smart_heading.features import (
            parse_styles_attributes,
        )

        style_attributes = parse_styles_attributes(file_path, warnings=parse_warnings)

    records = _read_document_records(
        doc,
        resolver,
        styles_outline,
        drawing_context,
        parse_warnings,
        style_attributes=style_attributes,
    )

    if not smart_enabled:
        return _assemble_blocks_legacy(records, parse_warnings, parse_metadata)

    # --- smart path (pipeline + landing guardrails) ---------------
    from lightrag.parser.docx.smart_heading import guardrails as _guards

    warnings_sink = parse_warnings if parse_warnings is not None else {}
    llm_judge = getattr(smart_heading_runtime, "llm_invoke", None)

    smart_result, read_records = _run_smart_heading(records, llm_judge, warnings_sink)
    if smart_result is None:
        # CB4 whole-document gate: too short for smart — baseline output,
        # zero LLM calls, TOC untouched.
        warnings_sink["smart_skipped_short_document"] = 1
        return _assemble_blocks_legacy(records, parse_warnings, parse_metadata)

    _restore_display_labels(read_records, smart_result)
    # The preservation check must see the same rendering as smart assembly.
    # Keep the originals for the independent outline-only fallback.
    smart_records = []
    for i, rec in enumerate(records):
        d = smart_result.decisions.get(i)
        heading = (
            d is not None and (d.is_heading or d.absorbed) and not d.is_title_block
        )
        smart_records.append(_render_footnotes(rec, heading))
    joined_heading_indices: set[int] = set()
    smart_blocks = _assemble_blocks_smart(
        smart_records,
        smart_result,
        parse_warnings,
        parse_metadata,
        joined_heading_indices=joined_heading_indices,
    )

    # Landing guardrails: any violation abandons the smart output for THIS
    # document and re-runs the baseline assembly. The shadow
    # baseline is synthesized from the SAME pass1 records in memory — no
    # extra IO, no re-parse.
    shadow_meta: dict = {}
    baseline_blocks = _assemble_blocks_legacy(records, None, shadow_meta)
    all_decisions = list(smart_result.decisions.values())
    i1_missing = _guards.verify_content_preservation(
        smart_records,
        smart_blocks,
        toc_indices=smart_result.toc_indices,
        # Retained TOC body + the ellipsis are output lines that come from no
        # record; subtract them so an injected copy can't mask a lost source
        # line (TOC retention).
        ignored_output_texts=[
            *smart_result.toc_kept_text.values(),
            *(
                [_guards.TOC_ELLIPSIS]
                if smart_result.toc_ellipsis_anchor is not None
                else []
            ),
        ],
        joined_heading_indices=joined_heading_indices,
    )
    i2_violations = _guards.verify_baseline_heading_retention(records, all_decisions)
    i3_violations = _guards.verify_anchor_semantics(all_decisions)
    length_ok = _guards.smart_output_length_ok(smart_blocks, baseline_blocks)
    if i1_missing or i2_violations or i3_violations or not length_ok:
        # Emit an ERROR *log* (not a bare stderr print) so the
        # event is visible to the repo's caplog-based assertions and any
        # structured log routing.
        logger.error(
            "[smart_heading] guardrail violation "
            "(I1 missing=%d, I2=%s, I3=%s, length_ok=%s); "
            "falling back to baseline output for this document.",
            len(i1_missing),
            i2_violations,
            i3_violations,
            length_ok,
        )
        warnings_sink["smart_fallback_baseline"] = 1
        if parse_metadata is not None:
            parse_metadata.pop("first_heading", None)
            # Baseline output ships baseline doc_title semantics too — the
            # smart-only explicit key must not survive the fallback.
            parse_metadata.pop("doc_title", None)
        return _assemble_blocks_legacy(records, parse_warnings, parse_metadata)

    # These are content claims, so they land only now that the smart output is
    # accepted — the CB4 skip and the guardrail fallback above both ship
    # baseline output with the TOC intact. Line-level counts are exact (the keep
    # budget is per visible line). ``smart_toc_removed_paragraphs`` keeps its
    # name to ease migration but its meaning NARROWS to "fully-dropped visible
    # TOC paragraphs" (a straddling, partly-kept record counts as kept, not
    # removed); the precise removal count is ``smart_toc_removed_lines``. All
    # three counts come from guardrails.plan_toc_output — the single visibility
    # / disposition source — never re-derived here.
    if smart_result.toc_removed_lines:
        warnings_sink["smart_toc_removed_lines"] = smart_result.toc_removed_lines
    if smart_result.toc_kept_lines:
        warnings_sink["smart_toc_kept_lines"] = smart_result.toc_kept_lines
    if smart_result.toc_fully_removed_paragraphs:
        warnings_sink["smart_toc_removed_paragraphs"] = (
            smart_result.toc_fully_removed_paragraphs
        )

    audit = dict(smart_result.audit)
    audit["shadow_diff"] = _guards.shadow_baseline_diff(smart_blocks, baseline_blocks)
    audit["fallback_sub_documents"] = smart_result.fallback_sub_docs
    if parse_metadata is not None:
        parse_metadata["smart_audit"] = audit
    return smart_blocks


def _swap_leading_label(text: str | None, old: str, new: str) -> str | None:
    """``text`` with its leading ``old`` label replaced by ``new``.

    Both labels are compared stripped, as the read pass strips the text it
    builds from them (``lvlText=" %1."``, a label with nothing after it).
    None when ``text`` does not open with ``old``: the caller then leaves the
    text as it is rather than guess where the label went.
    """
    old, new = old.strip(), new.strip()
    if not text or not old or not text.startswith(old):
        return None
    return new + text[len(old) :]


def _shadow_text(rec: ParagraphRecord) -> str | None:
    """``rec.text`` with the shadow label swapped in; None when unshadowed.

    Only a text the shadow label turns into a numbered line is shadowed. A
    label that reads as no numbering in decimal either (``제1차``) gains
    nothing from the swap, and unnumbered lines are what the smart pass copies
    into derived texts (title blocks, absorbed merge members) that have no
    prefix to restore; such a record keeps Word's label throughout.
    """
    if not rec.shadow_label:
        return None
    shadow_text = _swap_leading_label(rec.text, rec.label, rec.shadow_label)
    if shadow_text is None:
        return None
    from .smart_heading.guardrails import numbering_homophone_reason
    from .smart_heading.title_block import _has_real_numbering

    if not _has_real_numbering(shadow_text, numbering_homophone_reason):
        return None
    return shadow_text


def _allowed_letter_shadows(records: list[ParagraphRecord]) -> set[int]:
    """Indexes of the letter-shadowed records whose shadow the smart pass
    may take.

    A letter shadow reads as a. / a) / (a) whatever list level it came from,
    and the smart pass groups labels by ``series_key``, so a letter series
    (dotted, single-paren or double-paren) is taken only when every
    letter-shadowed record in it comes from one list level and no other
    record reads in it (a Latin a., or a typed one); see
    :attr:`NumberingResolver.SHADOW_LETTER_FORMATS`.
    """
    from .smart_heading.style_key import classify_numbering

    members: dict[tuple, list[int]] = {}
    sources: dict[tuple, set[tuple[str, int]]] = {}
    for index, rec in enumerate(records):
        if not rec.shadow_label or rec.letter_shadow_source is None:
            continue
        shadow_text = _swap_leading_label(rec.text, rec.label, rec.shadow_label)
        if shadow_text is None:
            continue
        cls = classify_numbering(shadow_text, numbering_format="lowerLetter")
        if cls is None:
            continue
        members.setdefault(cls.series_key(), []).append(index)
        sources.setdefault(cls.series_key(), set()).add(rec.letter_shadow_source)
    allowed = {key for key, found in sources.items() if len(found) == 1}
    for rec in records:
        if not allowed:
            break
        if not rec.text or rec.letter_shadow_source is not None:
            continue
        cls = classify_numbering(rec.text, numbering_format=rec.numbering_format)
        if cls is not None:
            allowed.discard(cls.series_key())
    return {index for key in allowed for index in members[key]}


def _without_compound_shadows(
    records: list[ParagraphRecord],
) -> list[ParagraphRecord]:
    """records with every compound shadow replaced by the label's plain
    shadow (or none): the labels as the smart pass reads them without the
    compound reading."""
    return [
        replace(
            rec,
            shadow_label=rec.plain_shadow_label,
            compound_shadow=False,
            plain_shadow_label=None,
        )
        if rec.compound_shadow
        else rec
        for rec in records
    ]


def _result_parents(smart_result) -> dict[int, int | None]:
    """Each heading's parent in a smart result: the nearest earlier heading
    of a lower level."""
    headings = sorted(
        (d.record_index, d.level)
        for d in smart_result.decisions.values()
        if d.is_heading and d.level is not None
    )
    parents: dict[int, int | None] = {}
    stack: list[tuple[int, int]] = []
    for index, level in headings:
        while stack and stack[-1][1] >= level:
            stack.pop()
        parents[index] = stack[-1][0] if stack else None
        stack.append((index, level))
    return parents


def _list_links(
    records: list[ParagraphRecord],
) -> tuple[dict[int, int], dict[int, int]]:
    """Each list paragraph's parent and sibling as its list states them.

    The parent is the nearest earlier paragraph of the same list at a
    shallower level; the sibling the nearest earlier one at the same level
    with no shallower one between. A paragraph without one is left out.
    """
    parents: dict[int, int] = {}
    siblings: dict[int, int] = {}
    open_levels: dict[str, list[tuple[int, int]]] = {}
    for index, rec in enumerate(records):
        if rec.list_level is None:
            continue
        lst, level = rec.list_level
        chain = open_levels.setdefault(lst, [])
        while chain and chain[-1][1] >= level:
            popped, popped_level = chain.pop()
            if popped_level == level:
                siblings[index] = popped
        if chain:
            parents[index] = chain[-1][0]
        chain.append((index, level))
    return parents, siblings


def _list_relation_matches(
    records: list[ParagraphRecord], smart_result
) -> dict[tuple[int, str, int], bool]:
    """For each relation :func:`_list_links` states between two headings,
    whether the smart result keeps it.

    - parent: the list parent is the heading's parent in the result
      (:func:`_result_parents`);
    - ancestor: a heading further up the list chain is among the heading's
      ancestors in the result;
    - sibling: both get the same level under the same parent in the result.
      Siblings are what judge a list's roots, which have no parent.
    """
    level_in_result = {
        d.record_index: d.level
        for d in smart_result.decisions.values()
        if d.is_heading and d.level is not None
    }
    parent_in_result = _result_parents(smart_result)
    list_parents, list_siblings = _list_links(records)
    matches: dict[tuple[int, str, int], bool] = {}
    for index, level in level_in_result.items():
        parent = list_parents.get(index)
        if parent in level_in_result:
            matches[(index, "parent", parent)] = parent_in_result[index] == parent
        ancestors_in_result = set()
        above = parent_in_result[index]
        while above is not None:
            ancestors_in_result.add(above)
            above = parent_in_result[above]
        ancestor = list_parents.get(parent) if parent is not None else None
        while ancestor is not None:
            if ancestor in level_in_result:
                matches[(index, "ancestor", ancestor)] = ancestor in ancestors_in_result
            ancestor = list_parents.get(ancestor)
        sibling = list_siblings.get(index)
        if sibling in level_in_result:
            matches[(index, "sibling", sibling)] = (
                level == level_in_result[sibling]
                and parent_in_result[index] == parent_in_result[sibling]
            )
    return matches


def _compound_reading_wins(
    records: list[ParagraphRecord], compound_result, plain_result
) -> bool:
    """Whether the compound reading improves on the plain one, judged by
    the document's own lists (:func:`_list_relation_matches`). It must:

    - keep every heading of the plain reading;
    - give each heading whose list names no heading as its parent (one in
      no list such as a typed Article 1, a list's root, or a child of a
      body-text list item) the parent the plain reading gave it, since no
      list says what is right for it, unless that parent is in its own
      list but no ancestor in it, which can only be wrong (2. under 1.b;
      the sibling relation judges it), or it nests the heading under its
      list parent, which it then reads as a heading;
    - break no list relation the plain reading kept;
    - score strictly higher, counting each kept relation as one and each
      broken one as minus one, so a heading it adds under the wrong parent
      counts against it.
    """
    if compound_result is None or plain_result is None:
        return False

    def heading_indices(result) -> set[int]:
        return {d.record_index for d in result.decisions.values() if d.is_heading}

    if not heading_indices(plain_result) <= heading_indices(compound_result):
        return False
    compound_parents = _result_parents(compound_result)
    plain_parents = _result_parents(plain_result)
    list_parents, _ = _list_links(records)

    def wrong_in_own_list(index: int, parent: int | None) -> bool:
        own = records[index].list_level
        theirs = records[parent].list_level if parent is not None else None
        if own is None or theirs is None or own[0] != theirs[0]:
            return False
        ancestor = list_parents.get(index)
        while ancestor is not None:
            if ancestor == parent:
                return False
            ancestor = list_parents.get(ancestor)
        return True

    if any(
        list_parents.get(index) not in plain_parents
        and not wrong_in_own_list(index, parent)
        and compound_parents.get(index) not in (parent, list_parents.get(index, parent))
        for index, parent in plain_parents.items()
    ):
        return False
    compound = _list_relation_matches(records, compound_result)
    plain = _list_relation_matches(records, plain_result)
    if any(ok and not compound.get(key, False) for key, ok in plain.items()):
        return False

    def score(matches: dict) -> int:
        return sum(1 if ok else -1 for ok in matches.values())

    return score(compound) > score(plain)


def _run_smart_heading(records: list[ParagraphRecord], llm_judge, warnings: dict):
    """Run the smart pass; return ``(result, records as it read them)``.

    A compound shadow (1.a read as 1.1) helps only when the level
    assignment then nests the whole outline as the document's lists do, and
    whether it does depends on the rest of the document. So a document with
    compound shadows is run both ways and the compound reading is kept only
    when :func:`_compound_reading_wins`; otherwise the plain reading is, as
    if no compound shadow existed. Both runs share one judge that answers a
    repeated prompt from memory, so a title-block window the two readings
    render alike costs one LLM call. Only the kept run's warnings are
    reported. The plain reading runs first; a document it finds too short
    for smart is not read a second time.
    """
    from lightrag.parser.docx.smart_heading.heading_flow import run_smart_heading

    if not any(rec.compound_shadow for rec in records):
        return (
            run_smart_heading(
                _smart_heading_view(records), llm_judge=llm_judge, warnings=warnings
            ),
            records,
        )
    judge = llm_judge
    if llm_judge is not None:
        answers: dict[tuple[str, str | None], str] = {}

        def judge(prompt: str, *, system_prompt: str | None = None) -> str:
            key = (prompt, system_prompt)
            if key not in answers:
                answers[key] = llm_judge(prompt, system_prompt=system_prompt)
            return answers[key]

    plain_records = _without_compound_shadows(records)
    compound_warnings: dict = {}
    plain_warnings: dict = {}
    plain_result = run_smart_heading(
        _smart_heading_view(plain_records), llm_judge=judge, warnings=plain_warnings
    )
    if plain_result is None:
        # Too short for smart on the plain reading, as on a document without
        # compound shadows: the compound reading is not run.
        warnings.update(plain_warnings)
        return None, plain_records
    compound_result = run_smart_heading(
        _smart_heading_view(records), llm_judge=judge, warnings=compound_warnings
    )
    if _compound_reading_wins(records, compound_result, plain_result):
        warnings.update(compound_warnings)
        return compound_result, records
    warnings.update(plain_warnings)
    return plain_result, plain_records


def _smart_heading_view(records: list[ParagraphRecord]) -> list[ParagraphRecord]:
    """The records as the smart pass reads them: shadow labels swapped in.

    A record whose label has a shadow rendering (``shadow_label``) is copied
    with that rendering in place of the label in ``text`` and
    ``full_text_raw``; every other record is the same object. A letter
    shadow (``letter_shadow_source``) is taken only when
    :func:`_allowed_letter_shadows` names it, and its copy also carries
    ``numbering_format`` lowerLetter, so it reads as letters, never as Roman
    numerals. The smart pass never writes to a record, so the originals keep Word's label
    for assembly, and :func:`_restore_display_labels` puts it back into the
    decision texts. A record whose text does not open with its label (never
    the case for text this module built), or whose shadow label does not
    read as numbering (:func:`_shadow_text`), is left unshadowed.
    """
    letter_shadows = _allowed_letter_shadows(records)
    view: list[ParagraphRecord] = []
    for index, rec in enumerate(records):
        letter = rec.letter_shadow_source is not None
        if letter and index not in letter_shadows:
            view.append(rec)
            continue
        shadow_text = _shadow_text(rec)
        if shadow_text is None:
            view.append(rec)
            continue
        view.append(
            replace(
                rec,
                text=shadow_text,
                numbering_format=("lowerLetter" if letter else rec.numbering_format),
                full_text_raw=_swap_leading_label(
                    rec.full_text_raw, rec.label, rec.shadow_label
                )
                or rec.full_text_raw,
            )
        )
    return view


def _restore_display_labels(records: list[ParagraphRecord], smart_result) -> None:
    """Put Word's label back into the texts the smart pass took from a view.

    Only a numbered line is shadowed (:func:`_shadow_text`), and the smart
    pass copies a numbered line's text to two places: its own decision, whose
    text only ever grows at the tail (a merge appends unnumbered lines, which
    carry no shadow), and a retained TOC line. The shadow label is therefore
    still the prefix of both. A text that no longer opens with it is left
    alone and keeps the shadow rendering: for a heading the
    content-preservation guardrail then rejects the smart output and the
    document falls back to the baseline assembly.
    """
    for decision in smart_result.decisions.values():
        rec = records[decision.record_index]
        if _shadow_text(rec) is not None:
            decision.text = (
                _swap_leading_label(decision.text, rec.shadow_label, rec.label)
                or decision.text
            )
    for index, kept in list(smart_result.toc_kept_text.items()):
        rec = records[index]
        if _shadow_text(rec) is not None:
            smart_result.toc_kept_text[index] = (
                _swap_leading_label(kept, rec.shadow_label, rec.label) or kept
            )


def _assemble_blocks_smart(
    records: list,
    smart_result,
    parse_warnings: dict | None,
    parse_metadata: dict | None,
    *,
    joined_heading_indices: set[int] | None = None,
) -> list:
    """Smart (pass3) assembly: rebuild blocks from records + HeadingDecisions.

    Same state machine as the legacy assembler; the differences are exactly
    the smart products — a detected TOC keeps its first few visible lines as
    body and collapses the rest to a single ``……`` (TOC retention), a
    title block seeds a level-0 block flagged ``is_title_block`` (heading = the
    plain main title) that then OWNS the following body up to the next heading
    / title / EOF (like an ordinary section heading owns its body),
    heading/level come from the decisions (merged texts, demotions to
    ``full_text_raw``), and ``parent_headings`` chains rebuild naturally from
    the final levels.

    ``joined_heading_indices``, when given, receives the index of every
    heading record whose soft-break lines were rendered as one line, for I1
    (:func:`guardrails.verify_content_preservation`).
    """
    # Module-level function: ``_guards`` is a local of extract_docx_blocks and
    # out of scope here, so import the shared ellipsis constant locally (mirrors
    # the flatten_heading_line import below; keeps smart-off from loading it).
    from .smart_heading.guardrails import TOC_ELLIPSIS

    decisions = smart_result.decisions
    toc_indices = smart_result.toc_indices
    kept_toc_text = smart_result.toc_kept_text
    toc_ellipsis_anchor = smart_result.toc_ellipsis_anchor

    # Non-lead members of every title block are emitted as part of their
    # lead record's composite block; their standalone rows must be skipped.
    # (Their sentinel decisions are NOT ``is_title_block``, so checking the
    # decision flag on each record misses them and double-emits the text.)
    # Populated lazily when a title lead is SUCCESSFULLY seeded
    # (below): a title verdict rejected for empty members must not silently
    # skip its members. A title lead's own index is always < its non-lead
    # member indices (single = (start,), multi = ascending index_map, table =
    # ascending member_tables), so seeding the lead before its members are
    # reached keeps the skip set correct.
    title_member_skip: set[int] = set()

    blocks: list = []
    current_heading = "Preface/Uncategorized"
    current_heading_level = 1
    current_heading_stack: dict[int, str] = {}
    current_parent_headings: list = []
    current_paragraphs: list = []
    current_is_title_block = False
    current_is_references = False
    first_heading_recorded = False

    if parse_metadata is not None:
        # Smart mode: the LLM title block is the ONLY doc_title source — no
        # title block means an explicitly EMPTY title ("前言"-style first
        # headings must not masquerade as the document title). The dedicated
        # key overrides ir_builder's first_heading/stem fallback chain;
        # first_heading below keeps its legacy any-heading semantics.
        parse_metadata["doc_title"] = smart_result.doc_title or ""
    if smart_result.doc_title and parse_metadata is not None:
        parse_metadata["first_heading"] = smart_result.doc_title
        first_heading_recorded = True

    def _flush():
        nonlocal current_paragraphs
        if current_paragraphs:
            _flush_current_block(
                blocks,
                current_heading,
                current_paragraphs,
                current_parent_headings,
                current_heading_level,
                current_is_title_block,
                current_is_references,
            )
            current_paragraphs = []

    for i, rec in enumerate(records):
        # Bibliography content gets its own block (session_type="references"),
        # keeping the current heading when the bibliography brings none.
        # Checked first, so it also governs retained TOC lines; a title-block
        # member is never bibliography (heading_flow skips such records).
        if (
            rec.kind in ("para", "table")
            and i not in title_member_skip
            and rec.in_references != current_is_references
        ):
            _flush()
            current_is_references = rec.in_references
            current_is_title_block = False
        if i in toc_indices:
            # TOC retention: a TOC line is KEPT (first visible lines as
            # body), the ellipsis anchor also emits one ``……``, and the rest
            # are DROPPED. Every branch ``continue``s before any heading /
            # title / table branch, so a retained line is never a heading.
            kept = kept_toc_text.get(i)
            if kept:
                current_paragraphs.append(
                    {"text": kept, "para_id": rec.para_id, "is_table": False}
                )
            if i == toc_ellipsis_anchor:
                current_paragraphs.append(
                    {"text": TOC_ELLIPSIS, "para_id": rec.para_id, "is_table": False}
                )
            continue
        if i in title_member_skip:
            continue  # non-lead title-block member, emitted with the lead
        if rec.kind in ("empty_para", "empty_table", "section_break"):
            continue

        d = decisions.get(i)
        if d is not None and d.absorbed:
            if rec.footnote_parts and rec.demoted_body_text:
                current_paragraphs.append(
                    {
                        "text": rec.demoted_body_text,
                        "para_id": rec.para_id,
                        "is_table": False,
                    }
                )
            continue  # text already merged into a preceding heading

        # The title-block lead branch must run BEFORE the plain-table branch:
        # a TABLE-channel lead is itself a table record — emitting it
        # as body content would discard the composed heading and drop every
        # non-lead member via title_member_skip.
        if d is not None and d.is_title_block and i == d.member_indices[0]:
            _flush()
            member_paras = []
            for m in d.member_indices:
                mrec = records[m]
                if mrec.kind == "para":
                    member_paras.append(
                        {
                            "text": mrec.text,
                            "para_id": mrec.para_id,
                            "is_table": False,
                        }
                    )
                elif mrec.kind == "table" and mrec.table_cell_features:
                    # Absorbed cover table: its cell texts ARE the title
                    # material (every cell passed the membership gate:
                    # short, non-body, no outline), so the block carries them
                    # verbatim and the <table> placeholder is dropped. I1
                    # only audits kind=="para" records — this explicit
                    # carry-over is what keeps absorption lossless.
                    cells = mrec.table_title_cells or (
                        t
                        for row in mrec.table_cell_features
                        for (t, _size, _outline) in row
                    )
                    cell_texts = [t.strip() for t in cells if t and t.strip()]
                    if cell_texts:
                        member_paras.append(
                            {
                                "text": "\n".join(cell_texts),
                                "para_id": mrec.para_id,
                                "para_id_end": mrec.para_id_end,
                                "is_table": False,
                            }
                        )
            if not member_paras:
                # Defensive: a title verdict with no emittable member content
                # is unreachable in practice — judge_title_block's locate-back
                # requires main_title to match a non-empty window — but we must
                # never crash (_build_unsplit_block indexes paragraphs[-1]) nor
                # silently mis-label. Warn, drop the degenerate lead, and do
                # NOT fall through to the heading branch (which would coerce
                # is_heading/level=0 into a level-1 heading). Members stay OUT
                # of title_member_skip so they are not silently dropped.
                logger.warning(
                    "[smart_heading] title-block lead at record %d has no "
                    "emittable member content; skipping title treatment",
                    i,
                )
                if parse_warnings is not None:
                    parse_warnings["title_block_empty_members"] = (
                        parse_warnings.get("title_block_empty_members", 0) + 1
                    )
                current_is_title_block = False
                continue
            main_title = (
                d.doc_title_heading
                or (d.title_parts[0] if d.title_parts else None)
                or d.composed_heading
                or d.text
            )
            if "\n" in main_title:
                # LLM verdicts are flattened at construction (_opt_str), but
                # the d.text fallback (hand-built decisions) still carries raw
                # soft breaks — same single-line rule as the plain branch.
                from .smart_heading.title_block import flatten_heading_line

                main_title = flatten_heading_line(main_title) or main_title
            title_heading = truncate_heading(main_title, rec.para_id)
            # Seed the block with the title cover; the following body joins the
            # SAME block so the title block OWNS its content up to the next
            # heading/title/EOF. (Earlier versions emitted the cover standalone
            # then let the body form a second same-heading block — the split
            # was the block-boundary bug, not a parent-heading one.)
            current_paragraphs = list(member_paras)
            current_heading = title_heading
            current_heading_level = 0
            current_parent_headings = []
            current_heading_stack = {0: title_heading}
            current_is_title_block = True
            # Skip the non-lead members' standalone rows (their content is
            # already carried above). Added HERE, on a successful seed only.
            title_member_skip.update(d.member_indices[1:])
            if not first_heading_recorded:
                if parse_metadata is not None:
                    parse_metadata["first_heading"] = title_heading
                first_heading_recorded = True
            continue

        if rec.kind == "table":
            current_paragraphs.append(
                {
                    "text": rec.text,
                    "para_id": rec.para_id,
                    "para_id_end": rec.para_id_end,
                    "is_table": True,
                    "_table_header": rec.table_header_rows,
                }
            )
            continue

        if d is not None and d.is_heading:
            level = max(1, int(d.level or 1))
            heading_para_id = rec.para_id
            heading_text = d.text
            if "\n" in heading_text:
                # A heading that still carries soft-break lines is
                # ONE title — render it as a single line (CJK-aware join),
                # or the I1 source paragraph can never match any output row.
                from .smart_heading.title_block import flatten_heading_line

                heading_text = flatten_heading_line(heading_text) or heading_text
                if joined_heading_indices is not None:
                    joined_heading_indices.add(i)
            truncated_text = truncate_heading(heading_text, heading_para_id)
            clean_heading_text = strip_heading_markdown_prefix(truncated_text)

            if not first_heading_recorded:
                if parse_metadata is not None:
                    parse_metadata["first_heading"] = clean_heading_text
                first_heading_recorded = True

            _flush()
            current_paragraphs.append(
                {
                    "text": render_heading_line(level, truncated_text),
                    "para_id": heading_para_id,
                    "is_table": False,
                }
            )
            current_heading = clean_heading_text
            current_heading_level = level
            current_is_title_block = False
            current_parent_headings = [
                current_heading_stack[lvl]
                for lvl in sorted(current_heading_stack.keys())
                if lvl < level
            ]
            current_heading_stack = {
                k: v for k, v in current_heading_stack.items() if k < level
            }
            current_heading_stack[level] = clean_heading_text

            if rec.demoted_body_text and not d.use_raw_text:
                current_paragraphs.append(
                    {
                        "text": rec.demoted_body_text,
                        "para_id": heading_para_id,
                        "is_table": False,
                    }
                )
        else:
            if d is not None and d.use_raw_text and rec.full_text_raw:
                current_paragraphs.append(
                    {
                        "text": rec.full_text_raw,
                        "para_id": rec.para_id,
                        "is_table": False,
                    }
                )
            else:
                current_paragraphs.append(
                    {"text": rec.text, "para_id": rec.para_id, "is_table": False}
                )
                if rec.demoted_body_text:
                    current_paragraphs.append(
                        {
                            "text": rec.demoted_body_text,
                            "para_id": rec.para_id,
                            "is_table": False,
                        }
                    )

    _flush()
    return blocks
