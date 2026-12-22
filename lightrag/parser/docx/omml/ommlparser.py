import re
import unicodedata
from xml.etree.cElementTree import Element

from ..content_controls import is_hidden_inline_control
from ..fields import nested_field_results
from ..ooxml import select_alternate_content_branch
from .utils import qn

# A delimiter character selects the glyph; the side it lands on selects \left or
# \right (see OMMLParser.parse_d). Keys must be NFKC-normalized, because that is
# the form _normalize_delimiter() hands the lookup: U+2329 LEFT-POINTING ANGLE
# BRACKET folds to U+3008 LEFT ANGLE BRACKET, so a U+2329 key is unreachable for
# any text that has been through NFC - which is most text, including anything a
# CJK IME produces. tests/parser/docx/test_omml_latex_delimiters.py pins it.
DELIMITER_MAP = {
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    "{": "\\{",
    "}": "\\}",
    # U+3008/U+3009; U+2329/U+232A fold here, so they need no key of their own.
    "〈": "\\langle",
    "〉": "\\rangle",
    "⟨": "\\langle",
    "⟩": "\\rangle",
    "⌊": "\\lfloor",
    "⌋": "\\rfloor",
    "⌈": "\\lceil",
    "⌉": "\\rceil",
    "|": "|",
    "‖": "\\|",
    # CJK brackets with no \left-compatible command of their own, mapped to the
    # nearest scalable delimiter. U+3010/U+3011 and U+3014/U+3015 both land on
    # [ ]: the glyph is approximate, which beats the parenthesis they used to
    # fall back to. The fullwidth forms need no entry - NFKC folds them onto
    # their ASCII counterparts above, including variants not enumerated here.
    "【": "[",
    "】": "]",
    "〔": "[",
    "〕": "]",
}
# These render at a fixed size, so they carry no \left / \right.
FIXED_SIZE_DELIMITER_MAP = {
    "⟦": "[\\![",
    "⟧": "]\\!]",
    # U+300A/U+300B, the one CJK pair with no single-glyph delimiter to borrow.
    "《": "\\langle\\!\\langle",
    "》": "\\rangle\\!\\rangle",
}


# The separator characters a fold may produce. 94 fullwidth characters fold
# onto ASCII, and the ones that stay a plain printing mark in math mode are
# these few; the rest carry meaning there - ＆ is an alignment tab, ％ comments
# out the rest of the line, ＇ becomes a prime on the preceding symbol, and a
# fullwidth letter or digit becomes a variable. An allowlist is the only shape
# that holds: the unsafe set cannot be enumerated, but the useful set is small.
# See _normalize_separator. A delimiter needs no such guard: its normalized
# character is only ever a lookup key, and an unmapped one falls back to the
# parenthesis rather than reaching the output.
_FOLDABLE_SEPARATORS = frozenset("|,;:./")

# An n-ary operator character with no command is emitted as \mathop{<char>}.
# Inside that group only these characters are LaTeX syntax: they would unbalance
# the group or demand an argument, and the whole formula would fail to render.
# %, #, $ and & need no entry: escape_text_specials escapes them on the
# finished string.
_NARY_GLYPH_ESCAPES = {
    "{": "\\{",
    "}": "\\}",
    "\\": "\\backslash",
    "_": "\\_",
    "^": "\\text{\\textasciicircum}",
    "~": "\\text{\\textasciitilde}",
}

# How far back _gap looks for the backslash of a control word. The longest
# one this module writes has 14 letters (\leftrightarrow); a longer run of
# letters is equation text, not a command name.
_CONTROL_WORD_WINDOW = 32

# WordprocessingML wrappers that may sit around math content inside an
# ``m:oMath``. Insertions and moved-to content are read, deletions and
# moved-from content skipped; the rest are transparent containers.
_W_SKIP_TAGS = frozenset({qn("w:del"), qn("w:moveFrom")})
_W_WRAPPER_TAGS = frozenset(
    {
        qn("w:ins"),
        qn("w:moveTo"),
        qn("w:fldSimple"),
        qn("w:hyperlink"),
        qn("w:sdt"),
        qn("w:sdtContent"),
        qn("w:customXml"),
        qn("w:smartTag"),
    }
)
_MC_ALTERNATE_CONTENT = qn("mc:AlternateContent")


def _normalize_delimiter(char: str | None) -> str | None:
    """Fold a Word delimiter character to the form the delimiter maps key on.

    Pass the value of a single ``m:begChr`` / ``m:endChr`` attribute and
    nothing else: NFKC is lossy over running text - it flattens superscripts,
    mathematical alphanumerics and ligatures - so it must never reach equation
    content. Normalizing here rather than at the lookup keeps every consumer of
    the character (the maps, and the matrix-flavour test below them) on one
    spelling. For ``m:sepChr`` use _normalize_separator instead.
    """
    if not char:
        return char
    return unicodedata.normalize("NFKC", char)


def _gap(text: str, piece: str) -> str:
    """Return what must stand between LaTeX already written and ``piece``.

    TeX reads the ASCII letters after a control word (``\\rangle``,
    ``\\triangleq``) as part of its name, so a piece that starts with a letter
    needs a space when ``text`` ends in one; everything else is joined as it
    is. Join sibling pieces as ``text += _gap(text, piece) + piece``.

    Both halves of that are a rule, because the join runs once per piece and
    the number of pieces comes from an uploaded document: only the last
    _CONTROL_WORD_WINDOW characters are read here, and the caller appends in
    place rather than building ``text + piece``, which copies ``text``.
    """
    head = piece[:1]
    if head.isascii() and head.isalpha():
        tail = text[-_CONTROL_WORD_WINDOW:]
        name = tail[tail.rfind("\\") + 1 :]
        if len(name) < len(tail) and name.isascii() and name.isalpha():
            return " "
    return ""


def _normalize_separator(char: str | None) -> str | None:
    """Fold a Word ``m:sepChr`` character only onto a plain printing mark.

    The separator is emitted verbatim between the elements, unlike a delimiter,
    which is only ever a lookup key. So the fold is allowed exactly where the
    result is one of _FOLDABLE_SEPARATORS and means nothing in math mode;
    anything else keeps the spelling Word wrote, which is the glyph the author
    chose and what this parser emitted before the fold.
    """
    normalized = _normalize_delimiter(char)
    if normalized in _FOLDABLE_SEPARATORS:
        return normalized
    return char


def escape_text_specials(latex: str) -> str:
    """Escape the %, #, $ and & that Word equation text carried into ``latex``.

    Word stores them as plain text ("50%", "$5"), but in LaTeX % comments out
    the rest of the equation, # is a parameter character, $ ends math mode and
    & is an alignment tab. The parser emits none of them itself, so every
    occurrence comes from text: a matrix cell separator or an equation-array
    alignment point is the sentinel ``_ALIGNMENT_TAB`` until
    ``restore_alignment_tabs`` runs.
    One preceded by an odd number of backslashes is already escaped; after an
    even number (a line break followed by the character) it is not. Run on the
    finished string, never per text run: Word may split "50\\%" between two
    runs, and the backslash must still count.
    """
    return re.sub(r"(?<!\\)((?:\\\\)*)([%#$&])", r"\1\\\2", latex)


# Emitted for every ``&`` that is LaTeX syntax - a matrix cell separator, an
# equation-array alignment point - and restored once the finished string has
# been escaped. It must survive as a sentinel until then: on the finished string
# a text ``&`` and an alignment tab are indistinguishable, and escaping per text
# run would count a backslash Word split into an earlier run wrongly.
# XML text cannot contain NUL, so the sentinel cannot collide with content.
_ALIGNMENT_TAB = "\x00"

# A literal brace in equation text is LaTeX grouping: it disappears from the
# output or leaves a group unbalanced. Text runs carry the sentinels below
# until the finished string is escaped, because the braces the parser itself
# writes are structural and must stay. XML text cannot contain these control
# characters, so they cannot collide with content.
_TEXT_LBRACE = "\x01"
_TEXT_RBRACE = "\x02"

# An "&" not escaped by a backslash: an even run of backslashes before it
# escapes itself, the same rule ``escape_text_specials`` applies.
_UNESCAPED_AMPERSAND = re.compile(r"(?<!\\)((?:\\\\)*)&")


def restore_alignment_tabs(latex: str) -> str:
    """Turn the sentinel ``parse_mr`` and ``parse_eq_arr`` emit back into ``&``."""
    return latex.replace(_ALIGNMENT_TAB, "&")


_TEXT_BRACE_ESCAPE = re.compile(r"(?<!\\)((?:\\\\)*)([\x01\x02])")


def _escape_text_brace(match: "re.Match[str]") -> str:
    brace = r"\{" if match.group(2) == _TEXT_LBRACE else r"\}"
    return match.group(1) + brace


def restore_text_braces(latex: str) -> str:
    r"""Turn the literal-brace sentinels back into escaped LaTeX braces.

    A brace already preceded by an odd number of backslashes is escaped by
    that backslash; adding another would turn ``\{`` into ``\\{``, a line
    break followed by an unbalanced group. Only an even run needs the escape.
    """
    latex = _TEXT_BRACE_ESCAPE.sub(_escape_text_brace, latex)
    return latex.replace(_TEXT_LBRACE, "{").replace(_TEXT_RBRACE, "}")


class OMMLParser:
    """
    Parser class for reading OMML and converting it into LaTeX.
    """

    _hidden: frozenset = frozenset()

    FUNCTION_MAP = {
        "sin": "\\sin",
        "cos": "\\cos",
        "tan": "\\tan",
        "cot": "\\cot",
        "sec": "\\sec",
        "csc": "\\csc",
        "sinh": "\\sinh",
        "cosh": "\\cosh",
        "tanh": "\\tanh",
        "coth": "\\coth",
        "sech": "\\operatorname{sech}",
        "csch": "\\operatorname{csch}",
        "log": "\\log",
        "ln": "\\ln",
        "min": "\\min",
        "max": "\\max",
        "lim": "\\lim",
    }

    def _normalize_func_name(self, content: str) -> str:
        if not content:
            return content
        if content.startswith("\\"):
            return content
        key = content.strip()
        mapped = self.FUNCTION_MAP.get(key)
        return mapped if mapped else content

    def parse(self, root: Element) -> str:
        """Convert an ``m:oMath`` element into a LaTeX string.

        This is the only entry point whose result is valid LaTeX: the recursive
        step, :meth:`_parse_element`, leaves text specials unescaped and emits
        alignment tabs and literal text braces as internal sentinels.
        """
        self._hidden = nested_field_results(root)
        try:
            return restore_text_braces(
                restore_alignment_tabs(escape_text_specials(self._parse_element(root)))
            )
        finally:
            self._hidden = frozenset()

    def _is_skipped(self, node) -> bool:
        return (
            node in self._hidden
            or node.tag in _W_SKIP_TAGS
            or is_hidden_inline_control(node)
        )

    def _parse_word_run(self, root: Element) -> str:
        """Read a ``w:r`` inside an equation as its ``w:t`` text."""
        text = ""
        for child in root:
            if child.tag == qn("w:t") and child.text:
                piece = self.parse_t(child)
                text += _gap(text, piece) + piece
        return text

    def _iter_content(self, root: Element):
        """Yield the children of ``root`` an equation is made of, in order.

        A Word wrapper is opened in place, so its children come out as if
        they were children of ``root``: of an ``mc:AlternateContent`` those of
        the branch a reader shows. What Word does not show is left out.
        """
        for child in root:
            if self._is_skipped(child):
                continue
            if child.tag == _MC_ALTERNATE_CONTENT:
                branch = select_alternate_content_branch(child)
                if branch is not None:
                    yield from self._iter_content(branch)
            elif child.tag in _W_WRAPPER_TAGS:
                yield from self._iter_content(child)
            else:
                yield child

    def _parse_child(self, child: Element) -> str:
        """LaTeX of one child :meth:`_iter_content` yields."""
        if child.tag in self.parsers:
            return self.parsers[child.tag](self, child)
        if child.tag == qn("w:r"):
            return self._parse_word_run(child)
        return ""

    def _parse_element(self, root: Element) -> str:
        """Recursive step behind :meth:`parse`; not valid LaTeX on its own."""
        text = ""
        try:
            if root.tag == qn("m:t"):
                return self.parse_t(root)
            for child in self._iter_content(root):
                piece = self._parse_child(child)
                text += _gap(text, piece) + piece
        except AttributeError:
            # In case of missing attributes on OMML tags,
            # we return an empty string (ref:issue_14)
            return ""
        return text

    def parse_e(self, root: Element) -> str:
        return self._parse_element(root)

    def parse_r(self, root: Element) -> str:
        # TODO: Add support for m:rPr and m:scr to support different character styles
        #    For now, we just parse the text content of m:r
        text = ""
        for child in root:
            piece = self._parse_element(child)
            text += _gap(text, piece) + piece
        return text

    def parse_t(self, root: Element):
        symbol_map = {
            "≜": "\\triangleq",
            "≝": "\\stackrel{\\tiny def}{=}",
            "≞": "\\stackrel{\\tiny m}{=}",
        }
        replacements = {
            "∞": "\\infty ",
            "<": "\\lt ",
            ">": "\\gt ",
            "≤": "\\leq ",
            "≥": "\\geq ",
        }
        text = root.text.split()
        if not text:
            return " "
        for i, t in enumerate(text):
            if t in symbol_map:
                # The mapped command carries structural braces of its own.
                text[i] = symbol_map[t]
                continue
            for key, value in replacements.items():
                t = t.replace(key, value)
            # A text brace is grouping in LaTeX; keep it as a sentinel so the
            # braces this module writes stay structural.
            text[i] = t.replace("{", _TEXT_LBRACE).replace("}", _TEXT_RBRACE)
        return " ".join(text)

    def parse_acc(self, root: Element) -> str:
        character_map = {
            768: "\\grave",
            769: "\\acute",
            770: "\\hat",
            771: "\\tilde",
            773: "\\bar",
            774: "\\breve",
            775: "\\dot",
            776: "\\ddot",
            780: "\\check",
            831: "\\overline{\\overline",
            8400: "\\overset\\leftharpoonup",
            8401: "\\overset\\rightharpoonup",
            8406: "\\overleftarrow",
            8407: "\\overrightarrow",
            8411: "\\dddot",
            8412: "\\ddddot",
            8417: "\\overset\\leftrightarrow",
            # U+0304 COMBINING MACRON and U+030A COMBINING RING ABOVE.
            772: "\\bar",
            778: "\\mathring",
            # U+0330 COMBINING TILDE BELOW: pandoc writes it for \utilde.
            816: "\\utilde",
            # Spacing forms of the same accents, which other editors write in
            # m:chr: pandoc writes U+203E for \bar, and LibreOffice Math writes
            # its accents as ` ´ ^ ~ ¯ ˘ ˇ ˙ ¨ ˚ (MS_GRAVE ... MS_CIRCLE in
            # starmath/inc/types.hxx).
            96: "\\grave",
            180: "\\acute",
            94: "\\hat",
            710: "\\hat",
            126: "\\tilde",
            732: "\\tilde",
            175: "\\bar",
            713: "\\bar",
            8254: "\\bar",
            728: "\\breve",
            729: "\\dot",
            168: "\\ddot",
            711: "\\check",
            730: "\\mathring",
        }
        text = ""
        accent = 770
        for child in root:
            if child.tag == qn("m:accPr"):
                for child2 in child:
                    if child2.tag == qn("m:chr"):
                        val = child2.attrib.get(qn("m:val"))
                        if val:
                            try:
                                accent = ord(val)
                            except TypeError:
                                pass

        accent_cmd = character_map.get(accent)
        if accent_cmd is None:
            # An accent without a command keeps its own glyph over the base:
            # falling back to \hat turned a mean x̄ into an estimate x̂.
            glyph = chr(accent)
            if 0x0300 <= accent <= 0x036F or unicodedata.category(glyph) in (
                "Cc",
                "Co",
                "Zl",
                "Zp",
            ):
                # KaTeX joins a combining diacritic onto the token before it
                # (here the brace) and rejects private-use, control and line
                # separator characters, so the formula would not render.
                glyph = f'\\char"{accent:04X}'
            accent_cmd = f"\\overset{{{_NARY_GLYPH_ESCAPES.get(glyph, glyph)}}}"
        text += accent_cmd + "{"
        for child in root:
            if child.tag == qn("m:e"):
                text += self._parse_element(child)
        text += "}"
        if accent == 831:
            text += "}"
        return text

    def parse_bar(self, root: Element) -> str:
        # m:pos defaults to "bot" when it, or its m:val, is absent, and Word
        # writes an underbar that way; only an explicit "top" is an overbar.
        text = "\\underline{"
        for child in root:
            if child.tag == qn("m:barPr"):
                for child2 in child:
                    if child2.tag == qn("m:pos"):
                        if child2.attrib.get(qn("m:val")) == "top":
                            text = "\\overline{"

        for child in root:
            if child.tag == qn("m:e"):
                text += self._parse_element(child)
        text += "}"
        return text

    def parse_border_box(self, root: Element) -> str:
        # Word draws a cancelled term as a border box with all four sides
        # hidden and a diagonal strike; boxing it reversed its meaning.
        props = {}
        content = ""
        for child in root:
            if child.tag == qn("m:borderBoxPr"):
                for child2 in child:
                    val = child2.attrib.get(qn("m:val"), "on")
                    props[child2.tag] = val.strip().lower() not in ("0", "off", "false")
            if child.tag == qn("m:e"):
                content += self._parse_element(child)
        hidden = all(
            props.get(qn(f"m:{side}"), False)
            for side in ("hideTop", "hideBot", "hideLeft", "hideRight")
        )
        text = content if hidden else f"\\boxed{{{content}}}"
        up = props.get(qn("m:strikeBLTR"), False)
        down = props.get(qn("m:strikeTLBR"), False)
        if up and down:
            text = f"\\xcancel{{{text}}}"
        elif up:
            text = f"\\cancel{{{text}}}"
        elif down:
            text = f"\\bcancel{{{text}}}"
        return text

    def parse_box(self, root: Element) -> str:
        text = ""
        for child in root:
            text += self._parse_element(child)
        return text

    def parse_group_chr(self, root: Element) -> str:
        character_map = {
            "←": "\\leftarrow",
            "→": "\\rightarrow",
            "↔": "\\leftrightarrow",
            "⇐": "\\Leftarrow",
            "⇒": "\\Rightarrow",
            "⇔": "\\Leftrightarrow",
        }
        text = "\\underbrace{"
        bottom = False
        for child in root:
            if child.tag == qn("m:groupChrPr"):
                for child2 in child:
                    if child2.tag == qn("m:chr"):
                        char = child2.attrib.get(qn("m:val"))
                        if char in character_map:
                            text = character_map[char]
                for child2 in child:
                    if (
                        child2.tag == qn("m:pos")
                        and child2.attrib.get(qn("m:val")) == "top"
                    ):
                        # If m:pos is set to "top", the symbol is supposed to
                        # be on top and the text is actually supposed to be under
                        bottom = True

        content = ""
        for child in root:
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
        if text == "\\underbrace{":
            if bottom:
                text = "\\overbrace{" + content + "}"
            else:
                text += content + "}"
        else:
            if not bottom:
                text = "\\overset{" + content + "}" + "{" + text + "}"
            else:
                text = "\\underset{" + content + "}" + "{" + text + "}"
        return text

    def parse_d(self, root: Element) -> str:
        # A delimiter character selects the glyph; the side it lands on selects
        # \left or \right. Word writes an opening character as endChr for a
        # half-open interval ("[0,1["), so a map with the side baked in needs
        # patch tables, and still emits \left in the end position for every
        # entry those tables miss.
        #
        # Word also stores whatever character the author typed, so a CJK IME
        # yields fullwidth and CJK brackets; _normalize_delimiter folds the ones
        # that have an equivalent, and DELIMITER_MAP carries the rest. An
        # unmapped character still falls back to the parenthesis pair -
        # valid LaTeX, wrong glyph - which is what every CJK bracket got.
        text = ""
        start_bracket = "("
        end_bracket = ")"
        seperator = "|"
        for child in root:
            if child.tag == qn("m:dPr"):
                for child2 in child:
                    # Only an ABSENT begChr / sepChr / endChr selects its
                    # default. One present without its schema-required m:val
                    # is drawn by Word (verified on Word for Mac 16.64) as no
                    # character, exactly like m:val="", so both read as "".
                    # A None separator would fail the whole document on the
                    # concatenation below.
                    if child2.tag == qn("m:begChr"):
                        start_bracket = (
                            _normalize_delimiter(child2.attrib.get(qn("m:val"))) or ""
                        )
                    if child2.tag == qn("m:endChr"):
                        end_bracket = (
                            _normalize_delimiter(child2.attrib.get(qn("m:val"))) or ""
                        )
                    if child2.tag == qn("m:sepChr"):
                        seperator = (
                            _normalize_separator(child2.attrib.get(qn("m:val"))) or ""
                        )

        # A named matrix or cases environment supplies its own delimiters.
        # It can only stand for the whole group if it is the sole expression.
        elements = root.findall(qn("m:e"))
        if len(elements) == 1:
            parts = [part for part in elements[0] if part.tag in self.parsers]
            if len(parts) == 1 and parts[0].tag == qn("m:eqArr"):
                # Only this array becomes cases. Nested arrays still need
                # their own aligned environment for row breaks and tabs.
                if start_bracket == "{" and not end_bracket:
                    return self.parse_eq_arr(parts[0], cases=True)
            if len(parts) == 1 and parts[0].tag == qn("m:m"):
                matrix = parts[0]
                if start_bracket == "(" and end_bracket == ")":
                    return self.parse_m(matrix, "pmatrix")
                if start_bracket == "|" and end_bracket == "|":
                    return self.parse_m(matrix, "vmatrix")
                if start_bracket == "‖" and end_bracket == "‖":
                    return self.parse_m(matrix, "Vmatrix")
                # CJK brackets such as 【 】 also map to square brackets.
                if (
                    DELIMITER_MAP.get(start_bracket) == "["
                    and DELIMITER_MAP.get(end_bracket) == "]"
                ):
                    return self.parse_m(matrix, "bmatrix")

        for child in elements:
            if text:
                text += seperator
            piece = self._parse_element(child)
            text += _gap(text, piece) + piece
        start = ""
        end = ""
        if start_bracket:
            if start_bracket in FIXED_SIZE_DELIMITER_MAP:
                start = FIXED_SIZE_DELIMITER_MAP[start_bracket] + " "
            else:
                start = "\\left" + DELIMITER_MAP.get(start_bracket, "(") + " "
        if end_bracket:
            if end_bracket in FIXED_SIZE_DELIMITER_MAP:
                end = " " + FIXED_SIZE_DELIMITER_MAP[end_bracket]
            else:
                end = " " + "\\right" + DELIMITER_MAP.get(end_bracket, ")")
        # \left and \right must come in pairs; "." is the empty delimiter
        # used when Word only specifies one side (e.g. a single opening brace).
        # The double brackets map to fixed-size sequences, not \left/\right.
        if "\\left" in start and "\\right" not in end:
            end += " \\right."
        elif "\\right" in end and "\\left" not in start:
            start = "\\left. " + start
        return start + text + end

    def parse_eq_arr(self, root: Element, *, cases: bool = False) -> str:
        rows = " \\\\ ".join(
            self._parse_eq_arr_row(child) for child in root if child.tag == qn("m:e")
        )
        if cases:
            return "\\begin{cases} " + rows + " \\end{cases}"
        # aligned, not eqnarray*: KaTeX (the WebUI's renderer) has no
        # eqnarray* and rejects the whole formula; MathJax and amsmath take both.
        return "\\begin{aligned}" + rows + "\\end{aligned}"

    def _parse_eq_arr_row(self, row: Element) -> str:
        """Parse one ``m:e`` row of an equation array, keeping its alignment points.

        Word stores an alignment point ("x&=1", the "&" of a piecewise
        function) as a plain "&" in the text of the row's own runs, so those
        become alignment tabs; an "&" inside a nested structure (a fraction, a
        matrix cell) is text and is escaped like any other.
        """
        text = ""
        # Backslashes the row ends in, updated from each piece alone: rescanning
        # the row per run is quadratic. Only their parity decides whether a
        # run's leading "&" is escaped, as escape_text_specials will count it.
        trailing = 0
        try:
            for child in self._iter_content(row):
                piece = self._parse_child(child)
                gap = _gap(text, piece)
                if gap:
                    trailing = 0
                if child.tag == qn("m:r") and "&" in piece:
                    lead = "\\" * (trailing % 2)
                    piece = _UNESCAPED_AMPERSAND.sub(
                        lambda m: m.group(1) + _ALIGNMENT_TAB, lead + piece
                    )[len(lead) :]
                stripped = piece.rstrip("\\")
                run = len(piece) - len(stripped)
                trailing = trailing + run if not stripped else run
                text += gap + piece
        except AttributeError:
            # Same fallback as _parse_element for an OMML tag missing attributes.
            return ""
        return text

    def parse_f(self, root: Element) -> str:
        text = "\\frac{"
        num = ""
        den = ""
        is_binom = False
        for child in root:
            if child.tag == qn("m:fPr"):
                for child2 in child:
                    if (
                        child2.tag == qn("m:type")
                        and child2.attrib.get(qn("m:val")) == "noBar"
                    ):
                        is_binom = True
            if child.tag == qn("m:num"):
                num = self._parse_element(child)
            if child.tag == qn("m:den"):
                den = self._parse_element(child)
        if is_binom:
            text = "\\genfrac{}{}{0pt}{}{"
        text += num + "}{" + den + "}"
        return text

    def parse_m(self, root: Element, environment: str = "matrix") -> str:
        rows = self._parse_element(root)[:-3]  # Remove the last row separator.
        return f"\\begin{{{environment}}} {rows}\\end{{{environment}}}"

    def parse_mr(self, root: Element) -> str:
        text = ""
        for child in root:
            if child.tag == qn("m:e"):
                text += self._parse_element(child) + f" {_ALIGNMENT_TAB} "
        return text[:-2] + "\\\\ "  # Drop the trailing cell separator

    def parse_func(self, root: Element) -> str:
        subscript = ""
        superscript = ""
        text = ""
        func_name = ""
        for child in root:
            if child.tag == qn("m:fName"):
                for child2 in child:
                    if child2.tag in [
                        qn("m:sSup"),
                        qn("m:sSub"),
                        qn("m:sSubSup"),
                        qn("m:r"),
                    ]:
                        for child3 in child2:
                            if child3.tag == qn("m:sub"):
                                subscript = self._parse_element(child3)
                            if child3.tag == qn("m:sup"):
                                superscript = self._parse_element(child3)
                            if child3.tag == qn("m:t") or child3.tag == qn("m:e"):
                                func_name += self._parse_element(child3)
                    elif child2.tag == qn("m:limLow"):
                        for child3 in child2:
                            if child3.tag == qn("m:lim"):
                                subscript += self._parse_element(child3)
                            if child3.tag == qn("m:e"):
                                func_name += self._parse_element(child3)
                    elif child2.tag in self.parsers:
                        func_name += self.parsers[child2.tag](self, child2)

            if child.tag == qn("m:e"):
                text += self._parse_element(child)
        # parse_t turns a whitespace-only run into " ", which would otherwise
        # keep an accumulated name such as "cos " out of FUNCTION_MAP. A name
        # that yields no text stays empty: substituting a default one (such as
        # "sin") silently changes the equation.
        func_name = func_name.strip()
        if func_name in ["lim", "max", "min"]:
            return f"\\{func_name}\\limits_{{{subscript}}}^{{{superscript}}}{{{text}}}"
        if func_name not in self.FUNCTION_MAP:
            return f"{{{func_name}}}^{{{superscript}}}_{{{subscript}}}{{{text}}}"
        return (
            self.FUNCTION_MAP[func_name]
            + f"_{{{subscript}}}^{{{superscript}}}{{{text}}}"
        )

    def _parse_limit(self, root: Element, script: str, stack: str) -> str:
        # A label written under (m:limLow) or over (m:limUpp) a base: "lim"
        # with "n→∞" below, an arrow or brace with text on it. Inside m:func
        # the name is handled by parse_func; elsewhere it reaches this.
        base = ""
        label = ""
        for child in root:
            if child.tag == qn("m:e"):
                base = self._normalize_func_name(self._parse_element(child))
            if child.tag == qn("m:lim"):
                label = self._parse_element(child)
        if base in ("\\lim", "\\max", "\\min"):
            return f"{base}\\limits{script}{{{label}}}"
        return f"\\{stack}{{{label}}}{{{base}}}"

    def parse_lim_low(self, root: Element) -> str:
        return self._parse_limit(root, "_", "underset")

    def parse_lim_upp(self, root: Element) -> str:
        return self._parse_limit(root, "^", "overset")

    def parse_s_sup(self, root: Element) -> str:
        content = ""
        exp_content = ""
        for child in root:
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
            if child.tag == qn("m:sup"):
                exp_content = self._parse_element(child)
        content = self._normalize_func_name(content)
        return f"{{{content}}}^{{{exp_content}}}"

    def parse_s_sub(self, root: Element) -> str:
        content = ""
        sub_content = ""
        for child in root:
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
            if child.tag == qn("m:sub"):
                sub_content = self._parse_element(child)
        content = self._normalize_func_name(content)
        return f"{{{content}}}_{{{sub_content}}}"

    def parse_s_sub_sup(self, root: Element) -> str:
        content = ""
        sub_content = ""
        exp_content = ""
        for child in root:
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
            if child.tag == qn("m:sub"):
                sub_content = self._parse_element(child)
            if child.tag == qn("m:sup"):
                exp_content = self._parse_element(child)
        content = self._normalize_func_name(content)
        return f"{{{content}}}_{{{sub_content}}}^{{{exp_content}}}"

    def parse_s_pre(self, root: Element) -> str:
        content = ""
        sub_content = ""
        exp_content = ""
        for child in root:
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
            if child.tag == qn("m:sub"):
                sub_content = self._parse_element(child)
            if child.tag == qn("m:sup"):
                exp_content = self._parse_element(child)
        return "{}^{" + exp_content + "}_{" + sub_content + "}{" + content + "}"

    def parse_phant(self, root: Element) -> str:
        # A phantom shows its base unless m:show is off; Word writes one for
        # \smash (base shown, height ignored) as well as \phantom (base hidden
        # but its space kept). Both had their whole base dropped.
        hidden = False
        content = ""
        for child in root:
            if child.tag == qn("m:phantPr"):
                for child2 in child:
                    if child2.tag == qn("m:show"):
                        val = child2.attrib.get(qn("m:val"), "on")
                        hidden = val.strip().lower() in ("0", "off", "false")
            if child.tag == qn("m:e"):
                # Not parse(): the base is escaped with the rest of the
                # equation, so a backslash before the phantom still counts.
                content = self._parse_element(child)
        return f"\\phantom{{{content}}}" if hidden else content

    def parse_rad(self, root: Element) -> str:
        content = ""
        order = ""
        for child in root:
            if child.tag == qn("m:deg"):
                order = self._parse_element(child)
            if child.tag == qn("m:e"):
                content += self._parse_element(child)
        if order:
            return f"\\sqrt[{order}]{{{content}}}"
        return f"\\sqrt{{{content}}}"

    def parse_nary(self, root: Element) -> str:
        character_map = {
            8719: "\\prod",
            8720: "\\coprod",
            8721: "\\sum",
            8747: "\\int",
            8748: "\\iint",
            8749: "\\iiint",
            8750: "\\oint",
            8751: "\\oiint",
            8752: "\\oiiint",
            8896: "\\bigwedge",
            8897: "\\bigvee",
            8898: "\\bigcap",
            8899: "\\bigcup",
            10752: "\\bigodot",
            10753: "\\bigoplus",
            10754: "\\bigotimes",
            10756: "\\biguplus",
            10758: "\\bigsqcup",
        }
        char = 8747
        for child in root:
            if child.tag == qn("m:naryPr"):
                for child2 in child:
                    if child2.tag == qn("m:chr"):
                        val = child2.attrib.get(qn("m:val"))
                        if val:
                            try:
                                char = ord(val)
                            except TypeError:
                                pass
        # An operator without a command keeps its own glyph: falling back to
        # \sum silently turned a direct sum or tensor product into a sum.
        text = character_map.get(char)
        if text is None:
            glyph = chr(char)
            text = f"\\mathop{{{_NARY_GLYPH_ESCAPES.get(glyph, glyph)}}}"
        sub = ""
        sup = ""
        content = ""
        for child in root:
            if child.tag == qn("m:sub"):
                sub = self._parse_element(child)
            if child.tag == qn("m:sup"):
                sup = self._parse_element(child)
            if child.tag == qn("m:e"):
                content = self._parse_element(child)
        if sub:
            text += f"_{{{sub}}}"
        if sup:
            text += f"^{{{sup}}}"
        text += "{" + content + "}"
        return text

    parsers = {
        qn("m:r"): parse_r,
        qn("m:acc"): parse_acc,
        qn("m:borderBox"): parse_border_box,
        qn("m:bar"): parse_bar,
        qn("m:box"): parse_box,
        qn("m:d"): parse_d,
        qn("m:e"): parse_e,
        qn("m:groupChr"): parse_group_chr,
        qn("m:f"): parse_f,
        qn("m:sSup"): parse_s_sup,
        qn("m:sSub"): parse_s_sub,
        qn("m:sSubSup"): parse_s_sub_sup,
        qn("m:sPre"): parse_s_pre,
        qn("m:t"): parse_t,
        qn("m:rad"): parse_rad,
        qn("m:phant"): parse_phant,
        qn("m:nary"): parse_nary,
        qn("m:eqArr"): parse_eq_arr,
        qn("m:func"): parse_func,
        qn("m:limLow"): parse_lim_low,
        qn("m:limUpp"): parse_lim_upp,
        qn("m:m"): parse_m,
        qn("m:mr"): parse_mr,
    }
