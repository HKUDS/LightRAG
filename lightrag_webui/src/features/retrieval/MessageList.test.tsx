/// <reference types="bun" />
import { afterEach, beforeAll, describe, expect, test } from 'bun:test'
import { act, cleanup, screen, within } from '@testing-library/react'

import { renderWithProviders } from '@/test/render'
import type { MessageWithError } from '@/types/retrieval'
import en from '@/locales/en.json'
import MessageList from './MessageList'

/**
 * The conversation is a live region: a screen reader must announce appended
 * messages and streamed answer text without the user going looking for them.
 * ONE POLITE log region carries the whole conversation — assertive would
 * interrupt the user mid-sentence, and a region per message would announce
 * the same tokens twice.
 */

const USER_QUESTION = 'What is LightRAG?'
const STREAMED_ANSWER = 'LightRAG is a graph-based retrieval framework.'

const conversation: MessageWithError[] = [
  { id: 'u1', role: 'user', content: USER_QUESTION },
  {
    id: 'a1',
    role: 'assistant',
    content: STREAMED_ANSWER,
    displayContent: STREAMED_ANSWER
  }
]

// Each ChatMessage loads its KaTeX plugins through a dynamic import on mount
// and then sets state. Warm those modules and flush the update inside act, as
// ChatMessage.test.tsx does — otherwise it lands after the test and React
// logs an act() warning.
beforeAll(async () => {
  await import('katex/contrib/mhchem')
  await import('katex/contrib/copy-tex')
  await import('rehype-katex')
})

afterEach(() => {
  cleanup()
})

describe('message list live region', () => {
  test('the conversation is one polite log region containing the streamed answer', async () => {
    renderWithProviders(
      <MessageList messages={conversation} isLoading={true} queryProgress={null} />
    )
    await act(async () => {})

    // Named, so assistive tech can identify the region.
    const logs = screen.getAllByRole('log', {
      name: en.retrievePanel.retrieval.conversationLabel
    })
    expect(logs).toHaveLength(1)
    const log = logs[0]
    expect(log.getAttribute('aria-live')).toBe('polite')

    // Both sides of the conversation sit inside the region, so a new user
    // message and the streaming assistant answer are both announced.
    expect(within(log).getByText(USER_QUESTION)).toBeInTheDocument()
    expect(within(log).getByText(STREAMED_ANSWER)).toBeInTheDocument()
  })
})
