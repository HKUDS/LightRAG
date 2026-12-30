/// <reference types="bun" />
import { afterEach, beforeAll, expect, test } from 'bun:test'
import { act, cleanup, fireEvent, waitFor } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import { ChatMessage } from './ChatMessage'

// ChatMessage loads its KaTeX plugins through a dynamic import on mount; warm
// the modules so the act() around the render flushes that state update.
beforeAll(async () => {
  await import('katex/contrib/mhchem')
  await import('katex/contrib/copy-tex')
  await import('rehype-katex')
})

afterEach(cleanup)

/**
 * Models write formulas with the LaTeX delimiters \( ... \) and \[ ... \] as
 * often as with dollars. Markdown alone reads "\(" as an escaped parenthesis
 * and prints the formula's source, so the math plugin must read both forms,
 * and only where Markdown reads prose.
 */
const ANSWER = [
  // A lone price dollar beside a formula must stay text.
  'At $5 each, the cost is \\(T_{\\text{extract}}\\) tokens.',
  '',
  'Dollar formulas keep working: $x^2$ calls.',
  '',
  // Two prices are no formula, and leave the Markdown between them alone.
  'Plans run from **$5**–$8 a month.',
  '',
  'In Brazil from R$ 5 to R$ 9.',
  '',
  // Neither are a price and the start of the next formula; a formula may
  // still touch a digit.
  'At $5 for $n$ calls, or $7 ($m$ calls), use a 3$\\times$3 kernel.',
  '',
  '\\[',
  'E = mc^2',
  '\\]',
  '',
  '> \\[',
  '> a = b',
  '> + c',
  '> \\]',
  '',
  // Not prose: none of these may become a formula or change.
  'Write `\\(code\\)` or see [Function](https://example.com/Function_\\(mathematics\\)).',
  '',
  '```tex',
  '\\(fenced\\) \\[block\\]',
  '```',
  '',
  // Still streaming: an unclosed delimiter is text, and takes nothing after it.
  'Unclosed \\(T_{ext and the tail.'
].join('\n')

test('formulas render and prices stay text, in the answer and in the reasoning', async () => {
  // Inside act, so the plugin-loaded state update is flushed with the render.
  const { container } = await act(async () =>
    renderWithProviders(
      <ChatMessage
        message={{
          id: 'a1',
          role: 'assistant',
          content: '',
          thinkingContent: 'From $5 to $8, check \\(a_1\\) first.',
          displayContent: ANSWER,
          thinkingTime: 1
        }}
      />
    )
  )

  const formulas = (selector: string) =>
    Array.from(container.querySelectorAll(selector), (node) =>
      node.querySelector('annotation')?.textContent?.trim()
    )

  await waitFor(() => expect(formulas('.katex')).toHaveLength(7))
  expect(formulas('.katex')).toEqual([
    'T_{\\text{extract}}',
    'x^2',
    'n',
    'm',
    '\\times',
    'E = mc^2',
    'a = b\n+ c'
  ])
  // The \[ ... \] blocks are display formulas, the others inline.
  expect(formulas('.katex-display .katex')).toEqual(['E = mc^2', 'a = b\n+ c'])

  const text = container.textContent ?? ''
  expect(text.includes('At $5 each, the cost is')).toBe(true)
  expect(text.includes('Plans run from $5–$8 a month.')).toBe(true)
  expect(text.includes('In Brazil from R$ 5 to R$ 9.')).toBe(true)
  expect(Array.from(container.querySelectorAll('strong'), (node) => node.textContent)).toEqual(['$5'])
  expect(text.includes('\\(code\\)')).toBe(true)
  expect(text.includes('\\(fenced\\) \\[block\\]')).toBe(true)
  expect(text.includes('Unclosed (T_{ext and the tail.')).toBe(true)
  expect(Array.from(container.querySelectorAll('a'), (link) => link.getAttribute('href'))).toEqual([
    'https://example.com/Function_(mathematics)'
  ])

  // The reasoning block starts collapsed next to an answer.
  fireEvent.click(container.querySelector<HTMLElement>('.cursor-pointer')!)
  await waitFor(() => expect(formulas('.katex')).toContain('a_1'))
  expect(container.textContent?.includes('From $5 to $8, check')).toBe(true)
})
