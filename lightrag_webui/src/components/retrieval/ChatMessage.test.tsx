/// <reference types="bun" />
import { afterEach, beforeAll, describe, expect, test } from 'bun:test'
import { act, cleanup, screen } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import type { MessageWithError } from '@/types/retrieval'
import { ChatMessage } from './ChatMessage'

/**
 * The message list is ONE polite live region (MessageList), and the query
 * session's stopwatch republishes the messages array every 100ms. A ticking
 * time text inside that region would be announced ten times a second and
 * drown the streamed answer, so the response-time label must be hidden from
 * the a11y tree while the query runs — and exposed with the final static time
 * once it ends, so finished and historical messages stay readable. Only that
 * label is hidden: the retrieval progress on the same row stays announced.
 */

const ANSWER = 'LightRAG is a graph-based retrieval framework.'

// ChatMessage loads its KaTeX plugins through a dynamic import on mount and
// then sets state. Warm those modules so the import resolves from cache, and
// flush the resulting state update inside act below — otherwise it lands in a
// LATER test (the DOM is process-wide) and React logs an act() warning there.
beforeAll(async () => {
  await import('katex/contrib/mhchem')
  await import('katex/contrib/copy-tex')
  await import('rehype-katex')
})

const flushKatex = (): Promise<void> => act(async () => {})

const answer = (responseTime: number, content = ANSWER): MessageWithError => ({
  id: 'a1',
  role: 'assistant',
  content,
  displayContent: content,
  responseTime
})

// Whether the element showing `text` is hidden from the a11y tree, by itself
// or by an ancestor. Extract a boolean instead of asserting on the node: a
// failing DOM-node assertion makes Bun serialise the whole element and the
// run appears to hang. Both an absent attribute and aria-hidden="false" mean
// exposed, so only 'true' counts as hidden.
const hiddenFromA11y = (text: string): boolean =>
  screen.getByText(text).closest('[aria-hidden="true"]') !== null

afterEach(() => {
  cleanup()
})

describe('timing row inside the conversation live region', () => {
  test('the ticking stopwatch is hidden while querying, exposed with the final time', async () => {
    // Before any answer text the row also carries the retrieval progress.
    const { rerender } = renderWithProviders(
      <ChatMessage
        message={answer(1.2, '')}
        isQuerying={true}
        activeProgress="retrieving_entities"
      />
    )
    await flushKatex()

    // Hidden from the a11y tree only — getByText still finds the label, so
    // the stopwatch stays painted for sighted users while it ticks.
    expect(hiddenFromA11y('Response time 1.2s')).toBe(true)
    // The progress beside it is NOT hidden with it: it changes a few times
    // per query, and it is the only sign of activity before the answer.
    expect(hiddenFromA11y('(Retrieving entities...)')).toBe(false)

    // The query ends: the same message settles on a DIFFERENT final time, so
    // the exposed-phase assertion cannot pass on the stale querying text.
    rerender(<ChatMessage message={answer(3.4)} isQuerying={false} />)
    await flushKatex()
    expect(hiddenFromA11y('Response time 3.4s')).toBe(false)
  })

  test('a historical message rendered without isQuerying keeps its time readable', async () => {
    // Restored conversations render ChatMessage without the prop (see
    // useQuerySession.test.tsx); the default must leave the row exposed.
    renderWithProviders(<ChatMessage message={answer(3.4)} />)
    await flushKatex()
    expect(hiddenFromA11y('Response time 3.4s')).toBe(false)
  })
})
