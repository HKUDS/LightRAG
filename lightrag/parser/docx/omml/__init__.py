"""
ABOUTME: OMML (Office Math Markup Language) to LaTeX conversion
"""

from .ommlparser import (
    OMMLParser,
    escape_text_specials,
    restore_matrix_cell_separators,
)


def convert_omml_to_latex(omml_element) -> str:
    """Convert an m:oMath XML element to a LaTeX string."""
    latex = escape_text_specials(OMMLParser().parse(omml_element))
    return restore_matrix_cell_separators(latex)
