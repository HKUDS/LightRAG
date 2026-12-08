// remark-math only reads dollar delimiters, while many models write formulas
// with the LaTeX ones: \( ... \) inline and \[ ... \] for display. Markdown
// takes "\(" as an escaped parenthesis, so such a formula shows as its source
// between plain brackets. Rewrite them to dollars before the text is parsed.

// One pass over the text. Whatever Markdown does not read as prose is matched
// first and returned untouched: code, and the places a URL is written, where
// "\(" is an escaped parenthesis of the address. A delimiter preceded by a
// backslash is the LaTeX line break "\\[2pt]" or an escaped backslash, not a
// delimiter.
const PATTERN = new RegExp(
  [
    '(?<skip>',
    // Fenced code block. Only a fence line closes it (the same marker on a
    // line of its own), not the marker inside the code; an unclosed block
    // runs to the end (still streaming).
    '^[ \\t]*(?<fence>`{3,}|~{3,})[^\\n]*(?:\\n[\\s\\S]*?)??(?:\\n[ \\t]*\\k<fence>[`~]*[ \\t]*$|(?![\\s\\S]))',
    // Code span: closed by a backtick run of the same length.
    '|(?<!`)(?<ticks>`+)(?!`)[\\s\\S]*?(?<!`)\\k<ticks>(?!`)',
    // Link or image destination, with an optional title.
    '|\\]\\((?:[^()\\\\\\s]|\\\\.|\\((?:[^()\\\\\\s]|\\\\.)*\\))*(?:[ \\t]+"[^"\\n]*")?\\)',
    // Link reference definition.
    '|^ {0,3}\\[[^\\]\\n]+\\]:[^\\n]*',
    // Bare or angle-bracketed URL.
    '|https?://[^\\s<>]+',
    ')',
    // \[ ... \]
    '|(?<!\\\\)\\\\\\[(?<display>[\\s\\S]+?)(?<!\\\\)\\\\\\]',
    // \( ... \), never across a blank line: a formula does not span paragraphs.
    '|(?<!\\\\)\\\\\\((?<inline>(?:[^\\n]|\\n(?![ \\t]*\\n))+?)(?<!\\\\)\\\\\\)'
  ].join(''),
  'gm'
)

// "\[1\]" or "\[1, 2\]" is an escaped citation marker, not a formula.
const CITATION = /^\s*\^?\d+(?:\s*,\s*\d+)*\s*$/

/**
 * Rewrite LaTeX `\( ... \)` and `\[ ... \]` formulas to the `$$ ... $$` form
 * remark-math parses. An unclosed delimiter is left as it is, so a formula
 * still being streamed stays plain text until it closes.
 */
export const normalizeMathDelimiters = (content: string): string => {
  // Cheap exit for the common case: no LaTeX delimiter at all.
  if (!content.includes('\\(') && !content.includes('\\[')) return content

  return content.replace(PATTERN, (match, ...args) => {
    const offset: number = args[args.length - 3]
    const groups: Record<string, string | undefined> = args[args.length - 1]
    if (groups.skip !== undefined) return match

    const body = groups.display ?? groups.inline ?? ''
    // A dollar inside would end the rewritten formula early.
    if (body.includes('$')) return match

    // Inline formulas take two dollars as well: remark-math reads "$$" as
    // inline math when it shares a line with the body. A single dollar would
    // pair with a lone "$" already in the text (a price) and turn the prose
    // between them into a formula.
    if (groups.inline !== undefined) return `$$${body.trim()}$$`

    if (CITATION.test(body)) return match
    // remark-math renders "$$" as a display formula only when the fences sit
    // on lines of their own. Give them those lines when the formula already
    // stands alone; inside a sentence, a list item's text or a table cell a
    // line break would split the block, so it stays inline there.
    const lineStart = content.lastIndexOf('\n', offset - 1) + 1
    const indent = content.slice(lineStart, offset)
    const end = offset + match.length
    const lineEnd = content.indexOf('\n', end)
    const rest = content.slice(end, lineEnd === -1 ? content.length : lineEnd)
    if (indent.trim() === '' && rest.trim() === '') {
      return `$$\n${indent}${body.trim()}\n${indent}$$`
    }
    return `$$${body.trim()}$$`
  })
}
