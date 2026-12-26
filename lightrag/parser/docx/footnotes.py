"""Resolve Word footnotes for the native and legacy DOCX readers."""

from collections.abc import Callable, Iterable

from docx.document import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from lxml.etree import _Element

from .content_controls import iter_blocks
from .zip_budget import DocxDecompressionBudgetError

_BLOCKS = frozenset({qn("w:p"), qn("w:tbl")})
_REFERENCE = qn("w:footnoteReference")
# Like repeated PPTX chart titles, additional copies aren't bounded by ZIP size.
_MAX_REPEATED_FOOTNOTE_CHARS = 16 * 1024 * 1024


def _note_id(element: _Element) -> int | None:
    # Both sides use ST_DecimalNumber, so "01" and "1" name the same note.
    try:
        return int(element.get(qn("w:id"), ""))
    except ValueError:
        return None


def resolve_footnotes(
    doc: Document,
    paragraph_text: Callable[[CT_P], str],
    table_rows: Callable[[CT_Tbl], Iterable[list[str]]],
    *,
    parse_warnings: dict | None = None,
) -> dict[_Element, str]:
    """Resolve body references once, leaving heading detection on the original XML."""
    try:
        part = doc.part.part_related_by(RT.FOOTNOTES)
    except KeyError:
        return {}

    # Image IDs are local to the footnotes part. The native image exporter
    # resolves document.xml relationships only, so these bytes won't be hashed.
    image_ids = {
        rel.rId
        for rel in part.rels.values()
        if rel.reltype == RT.IMAGE and not rel.is_external
    }
    notes = {
        _note_id(note): note
        for note in parse_xml(part.blob).iterchildren(qn("w:footnote"))
        if note.get(qn("w:type"), "normal") == "normal"
    }
    resolved = {}
    rendered: dict[int, str] = {}
    remaining = _MAX_REPEATED_FOOTNOTE_CHARS
    for ref in doc.element.body.iter(_REFERENCE):
        note_id = _note_id(ref)
        if note_id is None or note_id not in notes:
            continue
        if note_id in rendered:
            remaining -= len(rendered[note_id])
            if remaining < 0:
                raise DocxDecompressionBudgetError(
                    "DOCX repeated footnotes exceed the text limit"
                )
        else:
            note = notes[note_id]
            if image_ids and parse_warnings is not None:
                skipped = sum(
                    (node.get(qn("r:embed")) or node.get(qn("r:id"))) in image_ids
                    for node in note.iter()
                )
                if skipped:
                    key = "docx_footnote_image_skipped_count"
                    parse_warnings[key] = parse_warnings.get(key, 0) + skipped
            lines = []
            for block in iter_blocks(note, _BLOCKS):
                if block.tag == qn("w:p"):
                    lines.append(paragraph_text(block).strip())
                else:
                    # Outer tabs are empty cells. Keep them and the row breaks
                    # so a mark under different headers stays distinguishable.
                    lines.append("\n".join("\t".join(row) for row in table_rows(block)))
            rendered[note_id] = " ".join(line for line in lines if line)
        if text := rendered[note_id]:
            resolved[ref] = f" [Footnote: {text}]"
    return resolved


def inline_footnotes(container: _Element, notes: dict[_Element, str] | None) -> bool:
    """Inline references and report whether the rendered text changed."""
    if not notes:
        return False
    changed = False
    for ref in list(container.iter(_REFERENCE)):
        if text := notes.get(ref):
            run_text = OxmlElement("w:t")
            run_text.text = text
            ref.getparent().replace(ref, run_text)
            changed = True
    return changed
