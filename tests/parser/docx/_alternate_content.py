"""Build compatibility markup for both DOCX readers and the PPTX reader."""

from lxml import etree


def wrap_alternate(*choice, fallback=None, requires="w14"):
    """Move existing elements into an AlternateContent at their original
    position, and return the AlternateContent."""
    mc = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
    wrapper = etree.Element(mc + "AlternateContent")
    first = choice[0] if choice else fallback
    first.addprevious(wrapper)
    if choice:
        etree.SubElement(wrapper, mc + "Choice", Requires=requires).extend(choice)
    if fallback is not None:
        etree.SubElement(wrapper, mc + "Fallback").append(fallback)
    return wrapper


def add_alternate_blocks(document):
    """A paragraph and table in one choice, followed by a fallback-only block."""
    interval = document.add_paragraph("Service every 500 hours")
    load = document.add_table(rows=1, cols=1)
    load.cell(0, 0).text = "35 kg"
    obsolete = document.add_paragraph("Obsolete")
    wrap_alternate(interval._p, load._tbl, fallback=obsolete._p)
    wrap_alternate(fallback=document.add_paragraph("Fallback only")._p)
