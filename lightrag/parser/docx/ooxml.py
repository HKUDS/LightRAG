"""WordprocessingML helpers for DOCX extraction.

Kept free of python-docx and ElementTree imports so that both the
python-docx (lxml) code paths and the defusedxml readers can use it.
"""

from __future__ import annotations

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
MC_ALTERNATE_CONTENT = f"{{{MC_NS}}}AlternateContent"
_MC_CHOICE = f"{{{MC_NS}}}Choice"
_MC_FALLBACK = f"{{{MC_NS}}}Fallback"

_W_VAL = f"{{{W_NS}}}val"

# ST_OnOff values that switch a property off. The transitional schema also
# accepts "1" / "true" / "on" (and strict only "1" / "true" / "0" / "false");
# anything that is not one of these three spellings reads as on.
_OFF_VALUES = frozenset({"0", "false", "off"})


def is_on(elem) -> bool:
    """Whether an on/off property element (``<w:b/>``, ``<w:tblHeader/>`` ...) is on.

    Pass the element itself, after checking that it is present: an absent
    element means the property is not set here (inherited or off), which only
    the caller can decide. A present element without ``w:val`` is on, and so is
    any ``w:val`` other than ``"0"``, ``"false"`` or ``"off"``.

    Not for on/off *attributes* such as ``w:style/@w:default``: there an absent
    attribute means off.
    """
    return elem.get(_W_VAL) not in _OFF_VALUES


def is_deleted_table_row(element) -> bool:
    """Only a deletion on the row's own properties removes the whole row.

    A tracked deletion inside a cell leaves the surrounding row in place.
    """
    return (
        element.tag == f"{{{W_NS}}}tr"
        and element.find(f"{{{W_NS}}}trPr/{{{W_NS}}}del") is not None
    )


def is_deleted_table_cell(element) -> bool:
    """Only the cell's current properties count, not a ``w:tcPrChange`` snapshot."""
    return (
        element.tag == f"{{{W_NS}}}tc"
        and element.find(f"{{{W_NS}}}tcPr/{{{W_NS}}}cellDel") is not None
    )


# The Symbol font's code page (Adobe Symbol encoding, with the euro sign
# Windows puts at A0), from 0x20. Word's Insert Symbol writes a character of
# this font as w:sym, not as text. Greek capitals read as Greek letters, not
# as the INCREMENT / OHM signs Adobe also lists, and the pieces Adobe puts in
# the private use area read as their Unicode characters. NUL marks a code with
# no Unicode reading (60, 7F-9F, F0 and FF), which is dropped.
_SYMBOL_FONT_PAGE = (
    " !∀#∃%&∋()∗+,−./0123456789:;<=>?"
    "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"
    "\0αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼\0"
    + "\0"
    * 32
    + "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵"
    "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
    "◊⟨®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪\0⟩∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭\0"
)


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def sym_text(elem) -> str:
    """The character a ``w:sym`` stands for, or ``""`` when it has none.

    Only the Symbol font is read. Its ``w:char`` is four hex digits holding the
    font's own code, usually F000 plus the byte (F0B1 is ±), and it is read
    through the font's code page. Other symbol fonts have their own code pages
    (Wingdings F0FC is a check mark, and 00FC is the same slot), so their
    characters are dropped rather than guessed.
    """
    if (elem.get(f"{{{W_NS}}}font") or "").strip().lower() != "symbol":
        return ""
    char = elem.get(f"{{{W_NS}}}char") or ""
    if len(char) != 4 or not all(c in _HEX_DIGITS for c in char):
        return ""
    code = int(char, 16)
    if 0xF000 <= code <= 0xF0FF:
        code -= 0xF000
    if not 0x20 <= code <= 0xFF:
        return ""
    return _SYMBOL_FONT_PAGE[code - 0x20].replace("\0", "")


def select_alternate_content_branch(elem):
    """Return the first ``mc:Choice`` child, or ``mc:Fallback`` without one."""
    for child in elem:
        if isinstance(child.tag, str) and child.tag == _MC_CHOICE:
            return child
    for child in elem:
        if isinstance(child.tag, str) and child.tag == _MC_FALLBACK:
            return child
    return None


def iter_selected_children(container):
    """Yield direct children in order, expanding only the selected MC branch."""
    for child in container:
        if child.tag != MC_ALTERNATE_CONTENT:
            yield child
            continue
        branch = select_alternate_content_branch(child)
        if branch is not None:
            yield from iter_selected_children(branch)
