"""Which runs of a paragraph Word does not show: hidden text, and the runs
that sit inside the code of a complex field.

A complex field is ``w:fldChar`` begin, its code, separate, the result Word
shows, then end. The code may hold a whole nested field, as in
``{ IF { PAGE } = 1 "one" "many" }``: the nested field's cached result (``1``)
is part of the outer code, and Word shows only the outer result (``one``).
"""

from __future__ import annotations

from .content_controls import is_hidden_inline_control
from .ooxml import MC_NS, W_NS, is_on, select_alternate_content_branch

_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

_FLD_CHAR = f"{{{W_NS}}}fldChar"
_FLD_CHAR_TYPE = f"{{{W_NS}}}fldCharType"
_FLD_SIMPLE = f"{{{W_NS}}}fldSimple"
_RUN = f"{{{W_NS}}}r"
_MATH_RUN = f"{{{_M_NS}}}r"
_RUN_TAGS = (_RUN, _MATH_RUN)
_VANISH = f"{{{W_NS}}}vanish"
_OMATH = f"{{{_M_NS}}}oMath"
_OMATH_PARA = f"{{{_M_NS}}}oMathPara"
_MC_ALTERNATE_CONTENT = f"{{{MC_NS}}}AlternateContent"

# Run children that are not shown text: properties, field code, and the
# pagination marker Word leaves where it last broke the page.
_RUN_NON_CONTENT = frozenset(
    f"{{{W_NS}}}{tag}"
    for tag in (
        "rPr",
        "fldChar",
        "instrText",
        "delInstrText",
        "lastRenderedPageBreak",
    )
)

# Not part of the paragraph's final text: tracked deletions, and properties.
_SKIP = frozenset(f"{{{W_NS}}}{tag}" for tag in ("del", "moveFrom", "pPr", "rPr"))


def hidden_content(paragraph) -> frozenset:
    """The runs, ``m:oMath`` and ``m:oMathPara`` elements of ``paragraph`` that
    Word does not show: what :func:`nested_field_results` names, and each run
    formatted as hidden text.

    A run is hidden text when its own ``w:rPr`` turns ``w:vanish`` on, in a
    paragraph or in an equation (``m:r``). Hidden text inherited from a style
    is not read. A run that holds only field characters or field code is kept,
    so the walkers still see the fields around hidden text. An equation is
    never hidden as a whole here: the converter leaves out its hidden runs and
    keeps what its structure shows.
    """
    hidden = nested_field_results(paragraph)
    if next(paragraph.iter(_VANISH), None) is None:
        return hidden
    vanished = {
        run
        for run in paragraph.iter()
        if run.tag in _RUN_TAGS
        and _is_vanished(run)
        and any(child.tag not in _RUN_NON_CONTENT for child in run)
    }
    return hidden.union(vanished)


def _is_vanished(run) -> bool:
    vanish = run.find(f"{{{W_NS}}}rPr/{_VANISH}")
    return vanish is not None and is_on(vanish)


def nested_field_results(paragraph) -> frozenset:
    """The runs and ``m:oMath`` elements Word does not show because they hold a
    nested field's result inside another field's code, plus each
    ``m:oMathPara`` whose equations are all hidden, so no walker meets an
    empty display-equation wrapper.

    Only a field whose begin, separate and end all sit in this paragraph
    counts, and only a nested field that is closed inside the outer code. A run
    is hidden only when every piece of its content is. Anything left open or
    malformed keeps its text, as it reads without this check.
    """
    if (
        next(paragraph.iter(_FLD_CHAR), None) is None
        and next(paragraph.iter(_FLD_SIMPLE), None) is None
    ):
        return frozenset()

    # Document-order tokens: ("begin" | "separate" | "end", None) for field
    # delimiters, ("content", unit) for each piece of shown content, where
    # unit is the run or m:oMath it belongs to.
    tokens: list[tuple[str, object]] = []
    math_paras: list = []

    def scan(node, in_simple: bool) -> None:
        tag = node.tag
        if tag in _SKIP or is_hidden_inline_control(node):
            return
        if tag == _RUN:
            for child in node:
                if child.tag == _FLD_CHAR:
                    kind = child.get(_FLD_CHAR_TYPE)
                    # Inside a simple field a delimiter is malformed; it must
                    # not close the simple field or a field around it.
                    if kind in ("begin", "separate", "end") and not in_simple:
                        tokens.append((kind, None))
                elif child.tag not in _RUN_NON_CONTENT:
                    tokens.append(("content", node))
            return
        if tag == _OMATH:
            tokens.append(("content", node))
            return
        if tag == _MC_ALTERNATE_CONTENT:
            # Read only the branch the walkers read, so a delimiter repeated
            # in mc:Choice and mc:Fallback counts once.
            branch = select_alternate_content_branch(node)
            if branch is not None:
                scan(branch, in_simple)
            return
        if tag == _OMATH_PARA:
            math_paras.append(node)
        if tag == _FLD_SIMPLE:
            # A simple field is a whole field: begin, then its result runs.
            tokens.append(("begin", None))
            tokens.append(("separate", None))
            for child in node:
                scan(child, True)
            tokens.append(("end", None))
            return
        for child in node:
            scan(child, in_simple)

    for child in paragraph:
        scan(child, False)

    # Match delimiters with a stack. A field is hidden when it closes and began
    # in the code part of the field around it, which closes too; its content
    # then lies between its begin and end. A field nested in a hidden field's
    # result is inside that span already. Each frame is
    # [begin position, in code, parent frame, began in parent's code, closed].
    spans: list[tuple[int, int, list]] = []
    stack: list[list] = []
    for pos, (kind, _) in enumerate(tokens):
        if kind == "begin":
            parent = stack[-1] if stack else None
            stack.append([pos, True, parent, parent is not None and parent[1], False])
        elif kind == "separate" and stack:
            stack[-1][1] = False
        elif kind == "end" and stack:
            frame = stack.pop()
            frame[4] = True
            if frame[3]:
                spans.append((frame[0], pos, frame[2]))
    # A parent left open is malformed input: keep the text it would hide.
    hidden_depth = [0] * (len(tokens) + 1)
    for begin, end, parent in spans:
        if parent[4]:
            hidden_depth[begin] += 1
            hidden_depth[end] -= 1
    if not any(hidden_depth):
        return frozenset()

    shown_units = set()
    hidden_units = set()
    depth = 0
    for pos, (kind, unit) in enumerate(tokens):
        depth += hidden_depth[pos]
        if kind != "content":
            continue
        if depth > 0:
            hidden_units.add(unit)
        else:
            shown_units.add(unit)
    hidden = hidden_units - shown_units
    for math_para in math_paras:
        equations = [child for child in math_para if child.tag == _OMATH]
        if equations and all(eq in hidden for eq in equations):
            hidden.add(math_para)
    return frozenset(hidden)
