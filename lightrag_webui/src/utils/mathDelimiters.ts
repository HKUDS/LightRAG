import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'

// remark-math only reads dollar delimiters, while many models write formulas
// with the LaTeX ones: \( ... \) inline and \[ ... \] for display. Markdown
// takes "\(" as an escaped parenthesis, so such a formula shows as its source
// between plain brackets. Rewrite them to dollars before the text is parsed.
//
// Only prose may be rewritten: in code and in a link address "\(" is literal
// text. Which parts are prose is not guessed here. The text is parsed once
// with the plugins the renderer uses, and the rewrite runs only between the
// nodes below, each stretch on its own, so a formula never reaches into or
// across one of them.
const PROTECTED = [
  'code',
  'inlineCode',
  'html',
  'link',
  'image',
  'linkReference',
  'imageReference',
  'definition',
  'math',
  'inlineMath'
]

const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath)

// A delimiter preceded by a backslash is the LaTeX line break "\\[2pt]" or an
// escaped backslash, not a delimiter.
const FORMULA = new RegExp(
  [
    // \[ ... \]
    '(?<!\\\\)\\\\\\[(?<display>[\\s\\S]+?)(?<!\\\\)\\\\\\]',
    // \( ... \), never across a blank line: a formula does not span paragraphs.
    '|(?<!\\\\)\\\\\\((?<inline>(?:[^\\n]|\\n(?![ \\t]*\\n))+?)(?<!\\\\)\\\\\\)'
  ].join(''),
  'g'
)

// "\[1\]", "\[1, 2\]" or "\[^note\]" is an escaped citation or footnote
// marker, not a formula.
const CITATION = /^\s*(?:\^[^\s\]]+|\d+(?:\s*,\s*\d+)*)\s*$/

// The body without the padding inside its delimiters. A backslash followed by
// a space is the TeX control space, a command: that space stays.
const trimFormula = (body: string): string =>
  body.trim() + (/(?<!\\)(?:\\\\)*\\[ \t]+$/.test(body) ? ' ' : '')

type Range = [start: number, end: number]

// The nodes that hold a run of inline text. An inline formula lives in one.
const TEXT_BLOCKS = ['paragraph', 'heading', 'tableCell']

interface Structure {
  // The [start, end) offsets of every protected node, in document order.
  protectedRanges: Range[]
  // Of every block quote, nested ones included.
  quotes: Range[]
  // Of every text block.
  textBlocks: Range[]
}

const readStructure = (content: string): Structure => {
  const structure: Structure = { protectedRanges: [], quotes: [], textBlocks: [] }
  visit(parser.parse(content), (node) => {
    const start = node.position?.start.offset
    const end = node.position?.end.offset
    if (start === undefined || end === undefined) return
    if (node.type === 'blockquote') structure.quotes.push([start, end])
    if (TEXT_BLOCKS.includes(node.type)) structure.textBlocks.push([start, end])
    if (PROTECTED.includes(node.type)) {
      structure.protectedRanges.push([start, end])
      return 'skip'
    }
  })
  return structure
}

const rewriteProse = (content: string, from: number, to: number, structure: Structure): string => {
  const { quotes, textBlocks } = structure
  // Where the last formula written inline ended, in the source.
  let inlineEnd = -1
  return content.slice(from, to).replace(FORMULA, (match, ...args) => {
    const offset: number = from + args[args.length - 3]
    const groups: Record<string, string | undefined> = args[args.length - 1]

    const body = groups.display ?? groups.inline ?? ''
    // Nothing to render in an empty pair. A dollar inside would end the
    // rewritten formula early.
    if (body.trim() === '' || body.includes('$')) return match
    // Next to a dollar the new fence would join it into a longer run and
    // undo the formula that dollar belongs to.
    const after = offset + match.length
    if (content[offset - 1] === '$' || content[after] === '$') return match
    // A formula written inline ends in the text block it opens in. One that
    // would run into the next list item, table cell or heading has an
    // unclosed opener: that opener stays, and what follows it is read afresh.
    const crossesBlocks = !textBlocks.some(([start, end]) => start <= offset && after <= end)
    const keepOpener = (): string =>
      match.slice(0, 2) + rewriteProse(content, offset + 2, after, structure)
    if (groups.inline !== undefined && crossesBlocks) return keepOpener()

    // The line the formula opens on, up to the formula: its indent, and the
    // ">" markers when it sits in a block quote.
    const lineStart = content.lastIndexOf('\n', offset - 1) + 1
    const prefix = content.slice(lineStart, offset)
    // How many block quotes the formula is in, by the parser's own count, so
    // a quote inside a list item is counted like any other.
    const depth = quotes.filter(([start, end]) => start <= offset && offset < end).length
    // A formula written over several lines, as one line. The continuation
    // lines of a block quote carry its markers, which are not the formula's:
    // as many as the quote is deep, and a ">" after those is a comparison.
    const inlineForm = (): string => {
      const text = trimFormula(body)
      // A "%" comment runs to the end of its line: joined to the next line
      // it would take that line with it. Such a formula is left as written.
      if (text.includes('\n') && /(?<!\\)%/.test(text)) return match
      const oneLine = text.replace(new RegExp(`\\s*\\n(?:[ \\t]*>){0,${depth}}\\s*`, 'g'), ' ')
      // Two formulas with nothing between them: keep their fences apart, or
      // the four dollars read as one run.
      const gap = offset === inlineEnd ? ' ' : ''
      inlineEnd = after
      return `${gap}$$${oneLine}$$`
    }

    // Inline formulas take two dollars as well: remark-math reads "$$" as
    // inline math when it shares a line with the whole body, and as the
    // fence of a display formula when the line ends before the closing one,
    // hence the single line. A single dollar would pair with a lone "$"
    // already in the text (a price) and turn the prose between them into a
    // formula.
    if (groups.inline !== undefined) return inlineForm()

    if (CITATION.test(body)) return match
    // remark-math renders "$$" as a display formula only when the fences sit
    // on lines of their own. Give them those lines when the formula already
    // stands alone; inside a sentence, a list item's text or a table cell a
    // line break would split the block, so it stays inline there.
    const lineEnd = content.indexOf('\n', after)
    const rest = content.slice(after, lineEnd === -1 ? content.length : lineEnd)
    if (!/^[ \t>]*$/.test(prefix) || rest.trim() !== '') {
      return crossesBlocks ? keepOpener() : inlineForm()
    }

    // The body's own lines keep the indent and quote markers they have in
    // the source; only the fence lines, and a body that starts on the opening
    // line, need the prefix added.
    const lines = body.split('\n')
    const first = trimFormula(lines.shift()!)
    if (first !== '') lines.unshift(prefix + first)
    // The closing delimiter's line, when all it holds before the delimiter is
    // the quote's markers. One ">" more than the quote is deep is the
    // formula's own, as in "|x>".
    const closingLine = new RegExp(`^(?:[ \\t]*>){0,${depth}}[ \\t]*$`)
    if (lines.length > 1 && closingLine.test(lines[lines.length - 1])) lines.pop()
    return `$$\n${lines.join('\n')}\n${prefix}$$`
  })
}

/**
 * Rewrite LaTeX `\( ... \)` and `\[ ... \]` formulas to the `$$ ... $$` form
 * remark-math parses. An unclosed delimiter is left as it is, so a formula
 * still being streamed stays plain text until it closes. A formula inside a
 * link's text is not rewritten: the whole link is protected for its address.
 */
export const normalizeMathDelimiters = (source: string): string => {
  // No LaTeX delimiter at all, the common case: skip the extra parse.
  if (!source.includes('\\(') && !source.includes('\\[')) return source
  // Markdown reads every line ending alike; the rules below only know "\n".
  const content = source.replace(/\r\n?/g, '\n')

  let result = ''
  let position = 0
  const structure = readStructure(content)
  for (const [start, end] of structure.protectedRanges) {
    result += rewriteProse(content, position, start, structure) + content.slice(start, end)
    position = end
  }
  return result + rewriteProse(content, position, content.length, structure)
}
