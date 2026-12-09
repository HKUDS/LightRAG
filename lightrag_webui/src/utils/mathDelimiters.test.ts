import { describe, expect, test } from 'bun:test'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { visit } from 'unist-util-visit'
import { normalizeMathDelimiters } from './mathDelimiters'

// The formulas the renderer's parser finds in a text: "math" is a display
// formula, "inlineMath" an inline one.
const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath)
const formulasOf = (markdown: string): string[] => {
  const found: string[] = []
  visit(parser.parse(markdown), (node) => {
    if (node.type === 'math' || node.type === 'inlineMath') found.push(`${node.type}: ${node.value}`)
  })
  return found
}

const INLINE = '\\(a_1 + b\\)'
const DISPLAY = '\\[x^2\\]'
const WRAPPED = '\\(a +\nb\\)'
const MULTILINE = '\\[\nx\n= y\n\\]'

describe('normalizeMathDelimiters', () => {
  // What matters is what the parser makes of the rewritten text, wherever
  // the formula stands: one formula each, of the right kind, the body whole.
  test.each([
    ['inline at a line start', `${INLINE} is it`, ['inlineMath: a_1 + b']],
    ['inline formula alone', INLINE, ['inlineMath: a_1 + b']],
    ['wrapped inline at a line start', `${WRAPPED}\n\nnext paragraph`, ['inlineMath: a + b']],
    ['wrapped inline in a sentence', `so ${WRAPPED} ok`, ['inlineMath: a + b']],
    ['two formulas on a line', `${INLINE} and ${INLINE}`, ['inlineMath: a_1 + b', 'inlineMath: a_1 + b']],
    ['next to a price', `At $5 each, ${INLINE}`, ['inlineMath: a_1 + b']],
    ['CJK sentence', `成本为${INLINE}个令牌，${DISPLAY}。`, ['inlineMath: a_1 + b', 'inlineMath: x^2']],
    ['heading', `## About ${INLINE}`, ['inlineMath: a_1 + b']],
    ['bold', `**${INLINE}**`, ['inlineMath: a_1 + b']],
    ['table cells', `| a | b |\n|---|---|\n| ${INLINE} | ${DISPLAY} |`, ['inlineMath: a_1 + b', 'inlineMath: x^2']],
    ['list item text', `- ${DISPLAY}\n- text ${DISPLAY} more`, ['inlineMath: x^2', 'inlineMath: x^2']],
    ['standalone display', `So:\n${DISPLAY}\nDone`, ['math: x^2']],
    ['standalone multi-line display', `Text\n${MULTILINE}\nafter`, ['math: x\n= y']],
    ['multi-line display in a sentence', `so ${MULTILINE} ok`, ['inlineMath: x = y']],
    ['display with a LaTeX line break', '\\[\na \\\\[2pt]\nb\n\\]', ['math: a \\\\[2pt]\nb']],
    ['display under a list item', `1. step\n   ${DISPLAY}\n   then ${INLINE}`, ['math: x^2', 'inlineMath: a_1 + b']],
    [
      'block quote',
      `> ${WRAPPED.replace('\n', '\n> ')}\n> ${DISPLAY}\n>\n> ${MULTILINE.replace(/\n/g, '\n> ')}`,
      ['inlineMath: a + b', 'math: x^2', 'math: x\n= y']
    ],
    // Markdown reads "> > 0" as a nested quote, a block of its own, so the
    // opener before it is unclosed. Two markers of a two-deep quote are not.
    ['a continuation line Markdown reads as a nested quote', '> Let \\(x\n> > 0\\) hold.', []],
    ['a wrapped formula in a nested quote', '> > Let \\(x\n> > > 0\\) hold.', []],
    ['a comparison on a lazy continuation line', '> Let \\(x\n< 0\\) hold.', ['inlineMath: x < 0']],
    ['wrapped in a quote inside a list item', '- > Let \\(x\n  > +y\\) hold.', ['inlineMath: x +y']],
    ['formulas with nothing between', '\\(a\\)\\(b\\)\\[c\\]', ['inlineMath: a', 'inlineMath: b', 'inlineMath: c']],
    ['a ">" of the formula before the closing delimiter', '\\[\n|x\n>\\]\n\n> \\[\n> |y\n> >\\]', ['math: |x\n>', 'math: |y\n>']],
    // An unclosed opener must not reach into the next block for its closer.
    ['an unclosed opener in the list item before', '- Open \\(x\n- Next \\(y\\).', ['inlineMath: y']],
    ['an unclosed display opener in the list item before', '- Open \\[x\n- Next \\[y\\].', ['inlineMath: y']],
    ['an unclosed opener in the table cell before', '| a | b |\n|---|---|\n| \\(x | \\(y\\) |', ['inlineMath: y']],
    ['a display formula whose lines read as a list', '\\[\na = b\n+ c\n\\]', ['math: a = b\n+ c']],
    ['a trailing TeX control space', 'so \\(x\\ \\) and\n\\[y\\ \\]', ['inlineMath: x\\ ', 'math: y\\ ']],
    [
      'CRLF line endings',
      'Unclosed \\(x\r\n\r\nNext \\(a +\r\nb\\).\r\n\\[\r\nc\r\n\\]',
      ['inlineMath: a + b', 'math: c']
    ],
    // Touching a dollar formula: that one survives, the pair is left as is.
    ['touching a dollar formula', '\\(a\\)$b$ and $c$\\(d\\)', ['inlineMath: b', 'inlineMath: c']],
    // What is protected must not stop the formula after it.
    ['after a code span', `\`${INLINE}\` then ${INLINE}`, ['inlineMath: a_1 + b']],
    ['after a closed fence', `\`\`\`\n${INLINE}\n\`\`\`\n${INLINE}`, ['inlineMath: a_1 + b']],
    ['after a link', `[a](https://x.y/f_\\(1\\)) is ${INLINE}`, ['inlineMath: a_1 + b']]
  ])('%s', (_name, input, expected) => {
    expect(formulasOf(normalizeMathDelimiters(input))).toEqual(expected)
  })

  test.each([
    ['unclosed inline formula (still streaming)', 'cost \\(T_{ext'],
    ['unclosed display formula', 'So:\n\\[ E = mc'],
    ['inline formula across a blank line', 'a \\(b\n\nc\\) d'],
    ['fenced code block', '```tex\n\\(a\\) \\[b\\]\n```'],
    ['unclosed fenced code block', 'x\n~~~\n\\(a\\)'],
    ['code after a fence marker inside the block', '```py\nfence = "```"\nf = r"\\(x\\)"\n```'],
    ['indented code block', 'Code:\n\n    f = r"\\(x\\)"\n\nend'],
    ['HTML block', '<pre>\nf = r"\\(x\\)"\n</pre>'],
    ['dollar formula holding a nested delimiter', '$$\n\\text{if \\(a\\)}\n$$'],
    ['code span', 'write `\\(a\\)` or ``\\[b\\]``'],
    ['code span holding a shorter backtick run', '`` ` \\(a\\) ` ``'],
    ['link destination and title', '[F](https://en.wikipedia.org/wiki/Function_\\(mathematics\\) "a \\(b\\)")'],
    ['reference link and its definition', 'see [f_\\(x\\)]\n\n[f_\\(x\\)]: https://example.com/f_\\(x\\)'],
    ['reference image and its definition', '![f_\\(x\\)]\n\n[f_\\(x\\)]: https://example.com/f.png'],
    ['bare URL', 'see https://example.com/f_\\(x\\) there'],
    ['escaped backslash before the bracket', 'a \\\\(b\\\\) c'],
    ['escaped citation and footnote markers', 'see \\[1\\], \\[2, 3\\], \\[^4\\] and \\[^source\\]'],
    ['a wrapped formula holding a TeX comment', 'so \\(x % note\n+y\\) and \\[a % b\nc\\] ok'],
    ['image destination', '![F](https://example.com/f_\\(x\\).png)'],
    ['inline dollar formula holding a nested delimiter', 'a $\\text{if \\(x\\)}$ b'],
    ['empty delimiter pairs', 'a \\( \\) b\n\\[ \\]\n\\[\n\\]'],
    ['a dollar inside the formula', 'pay \\($5\\) now'],
    ['dollar formulas', 'a $x$ and $$y$$']
  ])('leaves %s alone', (_name, input) => {
    expect(normalizeMathDelimiters(input)).toBe(input)
  })

  test('only the delimiters change: indent, quote markers and the rest of the text stay', () => {
    expect(normalizeMathDelimiters(`- item\n  ${DISPLAY}\n\n> \\[\n> x\n> \\]\n\ncost \\( x \\) now`)).toBe(
      '- item\n  $$\n  x^2\n  $$\n\n> $$\n> x\n> $$\n\ncost $$x$$ now'
    )
  })
})
