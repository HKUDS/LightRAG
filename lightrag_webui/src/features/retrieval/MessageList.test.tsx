/// <reference types="bun" />
import { afterEach, beforeAll, describe, expect, jest, test } from 'bun:test'
import { act, cleanup, screen, within } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import type { MessageWithError } from '@/types/retrieval'
import en from '@/locales/en.json'
import MessageList, { ANNOUNCEMENT_LINGER_MS } from './MessageList'

/**
 * A screen reader must hear the WHOLE answer of a query. The visible list is
 * mutated on every streamed chunk, and announcing those mutations left only
 * the tail of the answer audible, so the list is a silent log and a visually
 * hidden status region does the announcing: progress while the query runs,
 * then the complete finished answer in a single update.
 */

const USER_QUESTION = 'What is LightRAG?'
const FIRST_PARAGRAPH = 'LightRAG is a **graph-based** retrieval framework.'
const ANSWER = `${FIRST_PARAGRAPH}\n\n- Local mode\n- Global mode`

const conversation = (answer: string): MessageWithError[] => [
  { id: 'u1', role: 'user', content: USER_QUESTION },
  {
    id: 'a1',
    role: 'assistant',
    content: answer,
    displayContent: answer,
    // Bubble chrome that must stay out of the announcement.
    responseTime: 3.4,
    thinkingTime: 2
  }
]

const statusLines = (): string[] =>
  Array.from(screen.getByRole('status').children, (line) => line.textContent ?? '')

// Each ChatMessage loads its KaTeX plugins through a dynamic import on mount
// and then sets state. Warm those modules and flush the update inside act —
// otherwise it lands after the test and React logs an act() warning.
beforeAll(async () => {
  await import('katex/contrib/mhchem')
  await import('katex/contrib/copy-tex')
  await import('rehype-katex')
})

afterEach(() => {
  if (jest.isFakeTimers()) jest.useRealTimers()
  cleanup()
})

describe('message list screen-reader announcement', () => {
  test('progress while streaming, then the whole finished answer, once', async () => {
    // Mid-stream: only the first paragraph has arrived.
    const { rerender } = renderWithProviders(
      <MessageList messages={conversation(FIRST_PARAGRAPH)} isLoading={true} queryProgress={null} />
    )
    await act(async () => {})

    // The conversation is a named log that does NOT announce its mutations.
    const logs = screen.getAllByRole('log', {
      name: en.retrievePanel.retrieval.conversationLabel
    })
    expect(logs).toHaveLength(1)
    expect(logs[0].getAttribute('aria-live')).toBe('off')
    expect(within(logs[0]).getByText(USER_QUESTION)).toBeInTheDocument()

    // The partial answer is not announced — only that an answer is coming.
    const status = screen.getByRole('status')
    expect(logs[0].contains(status)).toBe(false)
    expect(status.textContent).toBe(en.retrievePanel.chatMessage.progress.generating_response)

    // The query ends with the full answer: every block of it is announced,
    // from the first paragraph on, as rendered text (no markdown markup) and
    // without the timings.
    jest.useFakeTimers()
    rerender(<MessageList messages={conversation(ANSWER)} isLoading={false} queryProgress={null} />)
    await act(async () => {})
    expect(statusLines()).toEqual([
      'LightRAG is a graph-based retrieval framework.',
      'Local mode',
      'Global mode'
    ])

    // Then the region empties, so browsing the page does not meet the answer
    // twice; the visible answer stays.
    await act(async () => { jest.advanceTimersByTime(ANNOUNCEMENT_LINGER_MS) })
    expect(statusLines()).toEqual([])
    expect(within(screen.getByRole('log')).getByText('Global mode')).toBeInTheDocument()

    // A second query is announced like the first. Clearing the conversation
    // while its answer still lingers (the fake clock has not moved) removes
    // the hidden copy at once, not when the linger time runs out.
    rerender(<MessageList messages={conversation(ANSWER)} isLoading={true} queryProgress={null} />)
    rerender(<MessageList messages={conversation(ANSWER)} isLoading={false} queryProgress={null} />)
    await act(async () => {})
    expect(statusLines()).toHaveLength(3)
    rerender(<MessageList messages={[]} isLoading={false} queryProgress={null} />)
    expect(statusLines()).toEqual([])
  })

  test('a restored conversation is not announced', async () => {
    renderWithProviders(
      <MessageList messages={conversation(ANSWER)} isLoading={false} queryProgress={null} />
    )
    await act(async () => {})
    expect(screen.getByRole('status').textContent).toBe('')
  })
})
