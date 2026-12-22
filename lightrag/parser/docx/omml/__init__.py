"""
ABOUTME: OMML (Office Math Markup Language) to LaTeX conversion
"""

from .ommlparser import OMMLParser, _gap


def convert_omml_to_latex(omml_element) -> str:
    """Convert an m:oMath XML element to a LaTeX string."""
    return OMMLParser().parse(omml_element)


def control_word_gap(latex: str) -> str:
    """Return what must follow ``latex`` when plain text comes right after it.

    The converter ends some commands with a space (``\\leq ``) and others
    without one (``\\triangleq``, ``\\rangle``). TeX reads the letters after
    a control word as part of its name, so LaTeX written without an
    ``<equation>`` tag around it needs a space there: ``latex +
    control_word_gap(latex)``. Empty when ``latex`` does not end in a control
    word, also when it already ends in the converter's own space.
    """
    return _gap(latex, "a")
