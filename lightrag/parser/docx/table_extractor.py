#!/usr/bin/env python3
"""
ABOUTME: Extracts tables from DOCX with proper merged cell handling
ABOUTME: Vertically merged cells: content repeated in all rows with shared paraId
ABOUTME: Horizontally merged cells: content in first cell only
ABOUTME: Preserves superscript/subscript formatting with <sup>/<sub> markup
"""

from docx.table import Table
from docx.oxml.ns import qn
from typing import List

from .content_controls import is_hidden_inline_control, iter_blocks, iter_cells
from .fields import nested_field_results
from .footnotes import inline_footnotes
from .ooxml import (
    MC_ALTERNATE_CONTENT,
    is_on,
    select_alternate_content_branch,
    sym_text,
)
from .zip_budget import DocxTableExpansionBudget
from .drawing_image_extractor import (
    DrawingExtractionContext,
    extract_alternate_content_image_text,
    extract_drawing_placeholder_from_element,
    extract_vml_image_placeholder_from_element,
)

# Keep in sync with parse_document._SKIP_PARAGRAPH_TAGS — duplicated here to
# avoid a circular import between parse_document and table_extractor.
_SKIP_PARAGRAPH_TAGS = frozenset(
    {
        "del",
        "moveFrom",
        "commentRangeStart",
        "commentRangeEnd",
        "commentReference",
        "annotationRef",
    }
)


def extract_text_from_run_table(
    run_elem,
    qn_func,
    drawing_context: DrawingExtractionContext = None,
) -> str:
    """
    Extract text from a run element in table cell, preserving superscript/subscript with markup.

    Converts Word formatting to HTML-like tags:
    - Superscript: <sup>text</sup>
    - Subscript: <sub>text</sub>
    - Normal text: unchanged

    Args:
        run_elem: lxml run element (w:r)
        qn_func: qn function for namespace handling

    Returns:
        Text string with <sup>/<sub> markup for formatted portions
    """
    text = ""

    # Check for vertAlign in rPr (superscript/subscript)
    vert_align = None
    rPr = run_elem.find(qn_func("w:rPr"))
    if rPr is not None:
        vert_elem = rPr.find(qn_func("w:vertAlign"))
        if vert_elem is not None:
            vert_align = vert_elem.get(qn_func("w:val"))

    # Extract text content from run children
    for child in run_elem:
        tag = child.tag.split("}")[-1]  # Remove namespace
        if tag == "t" and child.text:
            text += child.text
        elif tag in ("tab", "ptab"):
            # w:ptab is an absolute position tab; same as the body walker.
            text += "\t"
        elif tag in ("br", "cr"):
            # Handle line breaks - textWrapping or no type = soft line break.
            # A w:cr (carriage return) has no type and breaks the line too.
            br_type = child.get(qn_func("w:type"))
            if br_type in (None, "textWrapping"):
                text += "\n"
            # Skip page and column breaks (layout elements)
        elif tag == "noBreakHyphen":
            # Non-breaking hyphen, written as a plain hyphen like the body walker.
            text += "-"
        elif tag == "sym":
            # A character from Insert Symbol, read like the body walker.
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
            # A phonetic guide (ruby): the word in w:rubyBase only, as in the
            # body walker.
            base = child.find(qn_func("w:rubyBase"))
            if base is not None:
                text += extract_paragraph_content_table(
                    base, qn_func, drawing_context=drawing_context
                )

    # Apply superscript/subscript markup if needed
    if text and vert_align == "superscript":
        return f"<sup>{text}</sup>"
    elif text and vert_align == "subscript":
        return f"<sub>{text}</sub>"

    return text


def extract_paragraph_content_table(
    para_elem,
    qn_func,
    drawing_context: DrawingExtractionContext = None,
) -> str:
    """
    Extract text and equations from a table cell paragraph in document order.

    Handles w:r (text runs), m:oMath (inline equations), and m:oMathPara
    (block equations). Recurses into container elements (e.g., w:hyperlink,
    w:ins, w:sdt, w:fldSimple, w:smartTag) to avoid dropping content, except
    a content control still showing its placeholder (see content_controls).

    Args:
        para_elem: lxml paragraph element (w:p)
        qn_func: qn function for namespace handling

    Returns:
        Text string with equations wrapped in <equation> tags
    """
    parts = []
    # A nested field's result inside another field's code is not shown.
    hidden = nested_field_results(para_elem)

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
                extract_text_from_run_table(
                    node,
                    qn_func,
                    drawing_context=drawing_context,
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

    for child in para_elem:
        append_from(child)

    return "".join(parts)


def _extract_cell_features(tc, qn_func, style_attributes, styles_outline) -> tuple:
    """Physical-cell features for the smart title-block table channel.

    Returns ``(text, effective_size_pt, has_outline)`` computed from the
    cell's OWN ``w:p`` children (direct or inside a content control, see
    ``content_controls`` — nested tables are excluded; vMerge-continue cells
    report their own, usually empty, text):

    - ``text``: visible source characters (``w:t`` via ``run_features``), so
      drawing/equation placeholders and auto-numbering labels never inflate
      the title-length gate;
    - ``effective_size_pt``: max per-paragraph char-weighted dominant size,
      resolved through the full cascade (run rPr > paragraph mark > style
      chain > docDefaults) — a bare ``run.font.size`` would miss inherited
      sizes;
    - ``has_outline``: any paragraph with a direct ``w:outlineLvl`` or a
      ``pStyle`` mapped by ``styles_outline`` (physical-outline cells are
      structural headings, never title-block material).
    """
    # Function-local import: the smart-off path must stay free of the
    # smart_heading package (same convention as parse_document).
    from lightrag.parser.docx.smart_heading.features import (
        extract_paragraph_physical_features,
    )

    texts = []
    max_size = None
    has_outline = False
    for para_elem in iter_blocks(tc, _PARAGRAPH_TAGS):
        phys = extract_paragraph_physical_features(para_elem, style_attributes)
        text = "".join(rf.text for rf in phys.run_features).strip()
        if text:
            texts.append(text)
        if phys.font_size_pt is not None and (
            max_size is None or phys.font_size_pt > max_size
        ):
            max_size = phys.font_size_pt
        if not has_outline:
            ppr = para_elem.find(qn_func("w:pPr"))
            if ppr is not None and ppr.find(qn_func("w:outlineLvl")) is not None:
                has_outline = True
            elif phys.style_id and styles_outline and phys.style_id in styles_outline:
                has_outline = True
    return ("\n".join(texts), max_size, has_outline)


_ROW_TAGS = frozenset({qn("w:tr")})
_PARAGRAPH_TAGS = frozenset({qn("w:p")})
_TABLE_TAG = qn("w:tbl")
# What a cell holds, in document order: paragraphs and nested tables.
_CELL_BLOCK_TAGS = frozenset({qn("w:p"), _TABLE_TAG})


def _grid_count(node, minimum: int) -> int:
    """Return a grid-column count from ``node``'s ``w:val``, at least ``minimum``.

    The DOCX is untrusted input: a missing element, a missing or non-integer
    ``w:val``, or a value below ``minimum`` all yield ``minimum``, so a bad
    attribute can neither shift cells nor fail the document.
    """
    if node is None:
        return minimum
    try:
        return max(int(node.get(qn("w:val"))), minimum)
    except (TypeError, ValueError):
        return minimum


def _grid_before(tr) -> int:
    """Return how many leading grid columns a ``w:tr`` leaves without a cell."""
    tr_pr = tr.find(qn("w:trPr"))
    return _grid_count(tr_pr.find(qn("w:gridBefore")) if tr_pr is not None else None, 0)


def _grid_span(tc) -> int:
    """Return how many grid columns a ``w:tc`` covers (``w:gridSpan``)."""
    tc_pr = tc.find(qn("w:tcPr"))
    # A span below 1 would stall or rewind the walk along the row: count it as 1.
    return _grid_count(tc_pr.find(qn("w:gridSpan")) if tc_pr is not None else None, 1)


def _row_grid_width(tr) -> int:
    """Return how many grid columns a ``w:tr``'s cells reach: its
    ``w:gridBefore`` plus every cell's ``w:gridSpan``."""
    return _grid_before(tr) + sum(_grid_span(tc) for tc, _hidden in iter_cells(tr))


def _nested_table_lines(
    tbl,
    parent: Table,
    numbering_resolver,
    drawing_context: DrawingExtractionContext,
    expansion_budget: DocxTableExpansionBudget,
) -> list[str]:
    """Return a table nested in a cell as one line per non-empty grid row,
    its cells joined by tabs, read with the same rules as the outer table.

    Its end is a table boundary for numbering, as a top-level table's is:
    a list inside it must not carry on into the paragraphs after it."""
    rows = TableExtractor.extract_with_metadata(
        Table(tbl, parent),
        numbering_resolver=numbering_resolver,
        drawing_context=drawing_context,
        expansion_budget=expansion_budget,
    )["rows"]
    if numbering_resolver is not None:
        numbering_resolver.reset_tracking_state()
    return ["\t".join(row) for row in rows if any(cell.strip() for cell in row)]


class TableExtractor:
    """
    Extract table content handling merged cells correctly.

    Merged cells in DOCX:
    - Horizontal: w:gridSpan specifies how many columns cell spans
    - Vertical: w:vMerge with val="restart" starts merge, subsequent cells continue

    Output format:
    - 2D list of strings
    - Vertically merged cells: content repeated in all rows, all rows use the same paraId (from start cell)
    - Horizontally merged cells: content in left-most position only, other positions empty
    """

    @staticmethod
    def extract(
        table: Table,
        numbering_resolver=None,
        drawing_context: DrawingExtractionContext = None,
    ) -> List[List[str]]:
        """
        Extract table to 2D string array.

        Args:
            table: python-docx Table object
            numbering_resolver: Optional NumberingResolver for extracting numbering

        Returns:
            List of rows, each row is list of cell text strings
        """
        result = TableExtractor.extract_with_metadata(
            table,
            numbering_resolver=numbering_resolver,
            drawing_context=drawing_context,
        )
        return result["rows"]

    @staticmethod
    def extract_with_metadata(
        table: Table,
        numbering_resolver=None,
        drawing_context: DrawingExtractionContext = None,
        style_attributes=None,
        styles_outline=None,
        expansion_budget: DocxTableExpansionBudget | None = None,
        footnotes: dict | None = None,
    ) -> dict:
        """
        Extract table to 2D string array with metadata (paraIds, header info).

        Vertical merge behavior:
        - All rows in a vertically merged region share the same content
        - All rows use the paraId from the merge start cell (for precise edit targeting)
        - A merge continues only from the row directly above: a row with no
          restart or continuation cell at that grid column ends it. A
          continuation below such a row repeats nothing; Word draws it as a
          separate empty cell, whether a normal cell or no cell (gridBefore)
          broke the merge. It keeps its own paraIds

        Grid alignment:
        - The table is as wide as its ``w:tblGrid``; cells past a narrower grid
          are left out. A table without grid columns (no ``w:tblGrid``, or one
          with no ``w:gridCol``) is as wide as its widest row: its
          ``w:gridBefore`` plus its cells' ``w:gridSpan``, so no cell is left out
        - A row that starts late (``w:gridBefore``) leaves its first grid
          columns empty, so its cells stay under the columns they are drawn in
        - Rows and cells inside a content control or custom XML markup count
          like direct ones, and so do paragraphs a cell wraps in one (see
          ``content_controls``). A cell inside a table of contents or
          placeholder control keeps its grid columns and paraIds but no text
          (nothing in it is extracted, so its images are not exported); a row
          inside one is left out

        Nested tables:
        - A table inside a cell is part of that cell's text, in document
          order with its paragraphs: one line per non-empty row, cells
          joined by tabs. Its paraIds never bound the outer cell, and it is
          charged to the same ``expansion_budget``
        - The paragraphs of a nested cell stay on separate lines, so one
          nested row can span several lines (as in the legacy extractor)

        Args:
            table: python-docx Table object
            numbering_resolver: Optional NumberingResolver for extracting numbering
            style_attributes: Optional smart_heading ``StyleAttributes``; when
                given, per-physical-cell features are collected for the
                title-block table channel (smart-only; legacy passes None)
            styles_outline: Optional style-id -> outline-level map used for
                the cell ``has_outline`` feature
            expansion_budget: The document's ``DocxTableExpansionBudget``,
                charged for each grid row and each repeated merged text; pass
                one per document. Without it the table gets its own.
            footnotes: Resolved notes, expanded only after measuring each cell.

        Returns:
            Dict with:
            - rows: 2D list of cell text strings
            - para_ids: 2D list of paraIds (first paraId in each cell, or None)
                        For vertically merged cells, all rows share the start cell's paraId
            - para_ids_end: 2D list of paraIds (last paraId in each cell, or None)
                            Continuations use the last paraId of their own cell
            - header_indices: indices of the repeating header rows: the
              rows marked ``w:tblHeader`` from the first row down to
              the first unmarked one
            - cell_features: per-row lists of PHYSICAL cells as
              ``(text, effective_size_pt, has_outline)`` tuples (one entry per
              ``w:tc`` — a gridSpan-merged full-width row is ONE cell), or
              None when ``style_attributes`` was not provided
            - title_cells: physical cell texts with notes restored for output
              when a cover table becomes a title block
        """
        tbl = table._tbl
        collect_features = style_attributes is not None
        if expansion_budget is None:
            expansion_budget = DocxTableExpansionBudget()

        # Get number of columns from tblGrid
        tbl_grid = tbl.find(qn("w:tblGrid"))
        num_cols = 0
        if tbl_grid is not None:
            num_cols = len(tbl_grid.findall(qn("w:gridCol")))
        if num_cols == 0:
            # No grid columns to read (Apache POI writes no w:tblGrid, pandoc
            # before 2.14 an empty one): take the widest row, so that no cell
            # is left out. A w:gridAfter adds no column, as it holds no cell.
            # A grid narrower than its rows is still taken as written.
            num_cols = max(
                (_row_grid_width(tr) for tr in iter_blocks(tbl, _ROW_TAGS)),
                default=0,
            )

        if num_cols == 0:
            return {
                "rows": [],
                "para_ids": [],
                "para_ids_end": [],
                "header_indices": [],
                "cell_features": [] if collect_features else None,
                "title_cells": None,
            }

        # Repeating header rows (w:tblHeader): only the run of marked rows that
        # starts at the first row. A marked row below an unmarked one is not
        # repeated by Word (the schema says the property "shall be ignored").
        header_indices = []
        for idx, tr in enumerate(iter_blocks(tbl, _ROW_TAGS)):
            trPr = tr.find(qn("w:trPr"))
            tbl_header = trPr.find(qn("w:tblHeader")) if trPr is not None else None
            if tbl_header is None or not is_on(tbl_header):
                break
            header_indices.append(idx)

        # Process each row by directly iterating <w:tr> elements
        grid = []
        para_ids_grid = []
        para_ids_end_grid = []  # Track last paraId in each cell
        cell_features_grid = [] if collect_features else None
        title_cells = [] if collect_features and footnotes else None
        vmerge_content = {}  # Track vertical merge by column: {col: {'text': str, 'para_id': str, 'para_id_end': str}}

        for tr in iter_blocks(tbl, _ROW_TAGS):
            # The grid row is num_cols wide whatever cells the row has.
            expansion_budget.spend(num_cols)
            row_data = [""] * num_cols  # Pre-fill with empty strings
            row_para_ids = [None] * num_cols  # Pre-fill with None
            row_para_ids_end = [None] * num_cols  # Pre-fill with None for last paraId
            row_cell_features = [] if collect_features else None
            grid_col = _grid_before(tr)
            merged_cols = set()  # columns whose vertical merge reaches this row

            # Iterate actual <w:tc> elements (each physical cell appears once)
            for tc, hidden in iter_cells(tr):
                if collect_features:
                    row_cell_features.append(
                        ("", None, False)
                        if hidden
                        else _extract_cell_features(
                            tc, qn, style_attributes, styles_outline
                        )
                    )
                # Measure the original text and font sizes before expanding notes.
                expanded = not hidden and inline_footnotes(tc, footnotes)
                # Reset numbering state when cell changes to prevent incorrect continuation
                if numbering_resolver is not None:
                    numbering_resolver.reset_tracking_state()

                tcPr = tc.find(qn("w:tcPr"))

                # Check gridSpan (horizontal merge)
                grid_span = _grid_span(tc)

                # Check vMerge (vertical merge)
                vmerge_elem = None
                vmerge_val = None
                if tcPr is not None:
                    vmerge_elem = tcPr.find(qn("w:vMerge"))
                    if vmerge_elem is not None:
                        vmerge_val = vmerge_elem.get(
                            qn("w:val")
                        )  # 'restart' or None (means 'continue')

                # Determine vMerge status
                is_vmerge_restart = vmerge_elem is not None and vmerge_val == "restart"
                is_vmerge_continue = vmerge_elem is not None and vmerge_val in (
                    None,
                    "continue",
                )
                is_normal_cell = vmerge_elem is None

                cell_text = ""
                cell_para_id = None
                cell_para_id_end = None  # Track last paraId in cell

                # Handle different vMerge cases
                if is_vmerge_restart or is_normal_cell:
                    # Extract content for restart or normal cells
                    # Get cell text with numbering support and format preservation
                    if hidden:
                        # Only the paraIds: extracting would still export its
                        # images (against the shared image budget) and count
                        # its list items.
                        for para_elem in iter_blocks(tc, _PARAGRAPH_TAGS):
                            para_id_attr = para_elem.get(
                                "{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
                            )
                            if para_id_attr:
                                if cell_para_id is None:
                                    cell_para_id = para_id_attr
                                cell_para_id_end = para_id_attr
                    elif numbering_resolver is not None:
                        # Extract text with numbering labels and superscript/subscript markup
                        cell_paragraphs = []
                        for para_elem in iter_blocks(tc, _CELL_BLOCK_TAGS):
                            if para_elem.tag == _TABLE_TAG:
                                cell_paragraphs.extend(
                                    _nested_table_lines(
                                        para_elem,
                                        table,
                                        numbering_resolver,
                                        drawing_context,
                                        expansion_budget,
                                    )
                                )
                                continue
                            # Capture paraId from each paragraph
                            para_id_attr = para_elem.get(
                                "{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
                            )
                            if para_id_attr:
                                if cell_para_id is None:
                                    cell_para_id = para_id_attr  # First paraId
                                cell_para_id_end = (
                                    para_id_attr  # Always update to get last
                                )

                            # Get text content with format preservation (superscript/subscript/equations)
                            para_text = extract_paragraph_content_table(
                                para_elem,
                                qn,
                                drawing_context=drawing_context,
                            )

                            # Get numbering label
                            label = numbering_resolver.get_label(para_elem)

                            # Combine label and text
                            if label:
                                full_text = f"{label} {para_text}".strip()
                            else:
                                full_text = para_text.strip()

                            if full_text:
                                cell_paragraphs.append(full_text)

                        cell_text = "\n".join(cell_paragraphs).replace("\x07", "")
                    else:
                        # Fallback to simple text extraction with format preservation
                        # Cannot use cell.text here, must extract from XML
                        para_texts = []
                        for para_elem in iter_blocks(tc, _CELL_BLOCK_TAGS):
                            if para_elem.tag == _TABLE_TAG:
                                para_texts.extend(
                                    _nested_table_lines(
                                        para_elem,
                                        table,
                                        None,
                                        drawing_context,
                                        expansion_budget,
                                    )
                                )
                                continue
                            # Capture paraId from each paragraph
                            para_id_attr = para_elem.get(
                                "{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
                            )
                            if para_id_attr:
                                if cell_para_id is None:
                                    cell_para_id = para_id_attr  # First paraId
                                cell_para_id_end = (
                                    para_id_attr  # Always update to get last
                                )

                            # Extract text with format preservation (superscript/subscript/equations)
                            para_text = extract_paragraph_content_table(
                                para_elem,
                                qn,
                                drawing_context=drawing_context,
                            )

                            if para_text:
                                para_texts.append(para_text.strip())
                        cell_text = "\n".join(para_texts).replace("\x07", "")

                    # Store content and paraIds for vMerge restart
                    if is_vmerge_restart:
                        vmerge_content[grid_col] = {
                            "text": cell_text,
                            "para_id": cell_para_id,
                            "para_id_end": cell_para_id_end,
                        }
                        merged_cols.add(grid_col)

                elif is_vmerge_continue:
                    # The continuation's own paraIds bound the range (uuid_end),
                    # whether or not a merge still reaches it.
                    for para_elem in iter_blocks(tc, _PARAGRAPH_TAGS):
                        para_id_attr = para_elem.get(
                            "{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
                        )
                        if para_id_attr:
                            if cell_para_id is None:
                                cell_para_id = para_id_attr
                            cell_para_id_end = para_id_attr
                    if grid_col in vmerge_content:
                        # Copy content and the restart's paraId (edit target)
                        merged_cols.add(grid_col)
                        cell_text = vmerge_content[grid_col]["text"]
                        cell_para_id = vmerge_content[grid_col]["para_id"]
                    # Otherwise no merge reaches it: Word draws a separate
                    # empty cell, so it keeps no text and its own paraIds.

                if hidden:
                    cell_text = ""

                # Place content at starting grid position only
                if grid_col < num_cols:
                    if is_vmerge_continue:
                        # Charged where the repeated text enters the grid: a
                        # hidden or off-grid continuation adds none.
                        expansion_budget.spend(len(cell_text))
                    row_data[grid_col] = cell_text
                    row_para_ids[grid_col] = cell_para_id
                    row_para_ids_end[grid_col] = cell_para_id_end

                if title_cells is not None:
                    title_cells.append(
                        cell_text if expanded else row_cell_features[-1][0]
                    )

                # Move grid position by gridSpan
                grid_col += grid_span

            # A normal cell, or no cell at all (gridBefore / gridAfter, a
            # short row), ends the merge in its column, even when empty.
            for col in [col for col in vmerge_content if col not in merged_cols]:
                del vmerge_content[col]

            grid.append(row_data)
            para_ids_grid.append(row_para_ids)
            para_ids_end_grid.append(row_para_ids_end)
            if collect_features:
                cell_features_grid.append(row_cell_features)

        return {
            "rows": grid,
            "para_ids": para_ids_grid,
            "para_ids_end": para_ids_end_grid,
            "header_indices": header_indices,
            "cell_features": cell_features_grid,
            "title_cells": title_cells,
        }
