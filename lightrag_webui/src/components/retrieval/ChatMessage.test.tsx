/// <reference types="bun" />
import { afterEach, beforeAll, expect, test } from 'bun:test'
import { act, cleanup, fireEvent, waitFor } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import { ChatMessage } from './ChatMessage'

// ChatMessage loads its KaTeX plugins through a dynamic import on mount; warm
// the modules so the render below only waits for the state update.
beforeAll(async () => {
  await import('katex/contrib/mhchem')
  await import('katex/contrib/copy-tex')
  await import('rehype-katex')
})

afterEach(cleanup)

test('formulas in LaTeX delimiters render in the answer and in the reasoning', async () => {
  // Inside act, so the plugin-loaded state update is flushed with the render.
  const { container } = await act(async () => renderWithProviders(
    <ChatMessage
      message={{
        id: 'a1',
        role: 'assistant',
        content: '',
        // Reasoning-only would hide nothing here: the answer is present, so
        // the reasoning starts collapsed and is opened below.
        thinkingContent: 'Check \\(a_1\\) first.',
        // The lone price dollar must stay text and not pair with the formula.
        displayContent: 'At $5 each, cost is \\(T_{\\text{extract}}\\) tokens.\n\n\\[\nE = mc^2\n\\]',
        thinkingTime: 1
      }}
    />
  ))

  const formulas = (selector: string) =>
    Array.from(container.querySelectorAll(selector), (node) =>
      node.querySelector('annotation')?.textContent?.trim()
    )

  await waitFor(() => expect(formulas('.katex')).toHaveLength(2))
  expect(formulas('.katex')).toEqual(['T_{\\text{extract}}', 'E = mc^2'])
  // The standalone \[ ... \] is a display formula, the \( ... \) is not.
  expect(formulas('.katex-display .katex')).toEqual(['E = mc^2'])
  expect(container.textContent?.includes('At $5 each, cost is')).toBe(true)
  // No delimiter source is left in the text.
  expect(container.textContent?.includes('(T_{')).toBe(false)

  fireEvent.click(container.querySelector<HTMLElement>('.cursor-pointer')!)
  await waitFor(() => expect(formulas('.katex')).toContain('a_1'))
})
