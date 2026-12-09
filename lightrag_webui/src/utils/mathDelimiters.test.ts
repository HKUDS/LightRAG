import { describe, expect, test } from 'bun:test'
import { normalizeMathDelimiters } from './mathDelimiters'

describe('normalizeMathDelimiters', () => {
  test.each([
    ['inline formula', 'cost \\(T_{\\text{extract}}\\) tokens', 'cost $$T_{\\text{extract}}$$ tokens'],
    ['inline padding is dropped', 'a \\( x \\) b', 'a $$x$$ b'],
    ['two formulas on a line stay separate', '\\(a\\) and \\(b\\)', '$$a$$ and $$b$$'],
    ['a formula may wrap over one line break', '\\(a +\nb\\)', '$$a +\nb$$'],
    ['standalone display formula gets fence lines', 'So:\n\\[ E = mc^2 \\]\nDone', 'So:\n$$\nE = mc^2\n$$\nDone'],
    ['multi-line display formula', '\\[\na \\\\[2pt]\nb\n\\]', '$$\na \\\\[2pt]\nb\n$$'],
    ['an indented display formula keeps its indent', '- item\n  \\[x\\]', '- item\n  $$\n  x\n  $$'],
    ['display formula inside a sentence stays on its line', '| a | \\[x^2\\] |', '| a | $$x^2$$ |'],
    // What is skipped must not stop the formula after it.
    ['after a code span', '`\\(a\\)` then \\(b\\)', '`\\(a\\)` then $$b$$'],
    ['after a closed fence', '```\n\\(a\\)\n```\n\\(b\\)', '```\n\\(a\\)\n```\n$$b$$'],
    ['after a link', '[a](https://x.y/f_\\(1\\)) is \\(b\\)', '[a](https://x.y/f_\\(1\\)) is $$b$$']
  ])('%s', (_name, input, expected) => {
    expect(normalizeMathDelimiters(input)).toBe(expected)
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
    ['code span','write `\\(a\\)` or ``\\[b\\]``'],
    ['code span holding a shorter backtick run', '`` ` \\(a\\) ` ``'],
    ['link destination and title', '[F](https://en.wikipedia.org/wiki/Function_\\(mathematics\\) "a \\(b\\)")'],
    ['link reference definition', '[fn]: https://example.com/f_\\(x\\)'],
    ['bare URL', 'see https://example.com/f_\\(x\\) there'],
    ['escaped backslash before the bracket', 'a \\\\(b\\\\) c'],
    ['escaped citation marker', 'see \\[1\\] and \\[2, 3\\]'],
    ['a dollar inside the formula', 'pay \\($5\\) now'],
    ['dollar formulas', 'a $x$ and $$y$$']
  ])('leaves %s alone', (_name, input) => {
    expect(normalizeMathDelimiters(input)).toBe(input)
  })
})
