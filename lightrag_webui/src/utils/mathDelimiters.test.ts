import { describe, expect, test } from 'bun:test'
import { normalizeMathDelimiters } from './mathDelimiters'

describe('normalizeMathDelimiters', () => {
  test.each([
    ['inline formula', 'cost \\(T_{\\text{extract}}\\) tokens', 'cost $T_{\\text{extract}}$ tokens'],
    ['inline padding is dropped', 'a \\( x \\) b', 'a $x$ b'],
    ['two formulas on a line stay separate', '\\(a\\) and \\(b\\)', '$a$ and $b$'],
    ['a formula may wrap over one line break', '\\(a +\nb\\)', '$a +\nb$'],
    ['standalone display formula gets fence lines', 'So:\n\\[ E = mc^2 \\]\nDone', 'So:\n$$\nE = mc^2\n$$\nDone'],
    ['multi-line display formula', '\\[\na \\\\[2pt]\nb\n\\]', '$$\na \\\\[2pt]\nb\n$$'],
    ['an indented display formula keeps its indent', '- item\n  \\[x\\]', '- item\n  $$\n  x\n  $$'],
    ['display formula inside a sentence stays on its line', '| a | \\[x^2\\] |', '| a | $$x^2$$ |']
  ])('%s', (_name, input, expected) => {
    expect(normalizeMathDelimiters(input)).toBe(expected)
  })

  test.each([
    ['unclosed inline formula (still streaming)', 'cost \\(T_{ext'],
    ['unclosed display formula', 'So:\n\\[ E = mc'],
    ['inline formula across a blank line', 'a \\(b\n\nc\\) d'],
    ['fenced code block', '```tex\n\\(a\\) \\[b\\]\n```'],
    ['unclosed fenced code block', 'x\n~~~\n\\(a\\)'],
    ['code span', 'write `\\(a\\)` or ``\\[b\\]``'],
    ['escaped backslash before the bracket', 'a \\\\(b\\\\) c'],
    ['escaped citation marker', 'see \\[1\\] and \\[2, 3\\]'],
    ['a dollar inside the formula', 'pay \\($5\\) now'],
    ['dollar formulas', 'a $x$ and $$y$$']
  ])('leaves %s alone', (_name, input) => {
    expect(normalizeMathDelimiters(input)).toBe(input)
  })

  test('rewrites a formula after code it skipped', () => {
    expect(normalizeMathDelimiters('`\\(a\\)` then \\(b\\)')).toBe('`\\(a\\)` then $b$')
  })
})
