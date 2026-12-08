import { afterEach, beforeEach, describe, expect, spyOn, test } from 'bun:test'
import { act, cleanup, fireEvent, screen } from '@testing-library/react'
import * as api from '@/api/lightrag'
import type { QueryRequest } from '@/api/lightrag'
import { ChatMessage } from '@/components/retrieval/ChatMessage'
import { createRetrievalHistoryStore } from '@/stores/retrievalHistory'
import type { RetrievalHistoryStore } from '@/stores/retrievalHistory'
import type { QuerySettings } from '@/stores/querySettings'
import type { MessageWithError } from '@/types/retrieval'
import { renderWithProviders } from '@/test/render'
import { useQuerySession } from './useQuerySession'

const HISTORY_KEY = 'test-query-session-error-history'
const FAILURE = 'LLM service failed: timeout'
const ANSWER = 'A successful answer'
const settings: QuerySettings = { mode: 'bypass', stream: true, history_turns: 0 }

function QuerySession({ historyStore, stream = true }: {
  historyStore: RetrievalHistoryStore
  stream?: boolean
}) {
  const session = useQuerySession({
    historyStore,
    getQuerySettingsSnapshot: () => ({ ...settings, stream })
  })
  return (
    <>
      <button disabled={session.isLoading} onClick={() => void session.submitQuery('My question')}>
        Send
      </button>
      <button onClick={session.handleStop}>Stop</button>
      {session.messages.map((message) => (
        <div
          key={message.id}
          role={message.isError ? 'alert' : undefined}
          data-role={message.role}
          data-latex={String(message.latexRendered)}
        >
          <ChatMessage message={message} />
        </div>
      ))}
    </>
  )
}

let previousHistory: string | null
let fetchSpy: ReturnType<typeof spyOn<typeof globalThis, 'fetch'>>
let querySpy: ReturnType<typeof spyOn<typeof api, 'queryText'>> | undefined
const requests: QueryRequest[] = []
let streamLines: Record<string, string>[]

beforeEach(() => {
  previousHistory = localStorage.getItem(HISTORY_KEY)
  localStorage.removeItem(HISTORY_KEY)
  requests.length = 0
  streamLines = [{ response: ANSWER }]
  const fetchResponse = async (_input: RequestInfo | URL, init?: RequestInit) => {
    requests.push(JSON.parse(init?.body as string))
    const body = streamLines.map((line) => JSON.stringify(line)).join('\n') + '\n'
    return new Response(body, { headers: { 'Content-Type': 'application/x-ndjson' } })
  }
  fetchSpy = spyOn(globalThis, 'fetch').mockImplementation(fetchResponse as typeof fetch)
})

afterEach(() => {
  cleanup()
  fetchSpy.mockRestore()
  querySpy?.mockRestore()
  querySpy = undefined
  if (previousHistory === null) localStorage.removeItem(HISTORY_KEY)
  else localStorage.setItem(HISTORY_KEY, previousHistory)
})

const send = async () => {
  // Keep the request completion in the same React batch as submission. The
  // history write must not rely on React having evaluated a state updater.
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  })
}

const persistedAssistant = (): MessageWithError => {
  const envelope = JSON.parse(localStorage.getItem(HISTORY_KEY)!)
  return envelope.state.history.find((message: MessageWithError) => message.role === 'assistant')
}

describe('query error persistence', () => {
  for (const failure of ['stream', 'partial stream', 'non-stream'] as const) {
    test(`${failure} failures stay classified after reload and are dropped from bypass history as a turn`, async () => {
      const isStreaming = failure !== 'non-stream'
      if (isStreaming) {
        streamLines = failure === 'partial stream'
          ? [{ response: 'Partial answer' }, { error: FAILURE }]
          : [{ error: FAILURE }]
      } else {
        querySpy = spyOn(api, 'queryText').mockRejectedValue(new Error(FAILURE))
      }
      const view = renderWithProviders(
        <QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} stream={isStreaming} />
      )
      await send()
      expect(screen.getByRole('alert').textContent).toContain(FAILURE)
      expect(persistedAssistant().isError).toBe(true)

      view.unmount()
      querySpy?.mockRestore()
      querySpy = undefined
      const restoredStore = createRetrievalHistoryStore(HISTORY_KEY)
      renderWithProviders(<QuerySession historyStore={restoredStore} />)
      expect(screen.getByRole('alert').textContent).toContain(FAILURE)
      expect(restoredStore.getState().history[1].isError).toBe(true)

      streamLines = [{ response: ANSWER }]
      requests.length = 0
      await send()
      expect(requests).toHaveLength(1)
      // The failed turn is dropped as a pair: neither the diagnostic nor the
      // question it never answered reaches the model.
      expect(requests[0].conversation_history).toEqual([])
      expect(screen.queryAllByText(ANSWER)).toHaveLength(1)
    })
  }

  for (const stream of [true, false]) {
    test(`${stream ? 'stream' : 'non-stream'} success remains eligible for bypass history after reload`, async () => {
      if (!stream) {
        querySpy = spyOn(api, 'queryText').mockResolvedValue({ response: ANSWER })
      }
      const view = renderWithProviders(
        <QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} stream={stream} />
      )
      await send()
      expect(screen.queryAllByRole('alert')).toHaveLength(0)
      expect(persistedAssistant().isError === true).toBe(false)
      expect(persistedAssistant().content).toBe(ANSWER)

      view.unmount()
      querySpy?.mockRestore()
      querySpy = undefined
      renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
      expect(screen.queryAllByRole('alert')).toHaveLength(0)
      expect(screen.queryAllByText(ANSWER)).toHaveLength(1)

      requests.length = 0
      await send()
      expect(requests).toHaveLength(1)
      expect(requests[0].conversation_history).toEqual([
        { role: 'user', content: 'My question' },
        { role: 'assistant', content: ANSWER }
      ])
    })
  }
})

// A stream the test feeds line by line, so a render can be observed between
// two chunks. `end` closes it; an abort errors it, as fetch does.
const openStream = () => {
  let streamController!: ReadableStreamDefaultController<Uint8Array>
  fetchSpy.mockImplementation((async (_input: RequestInfo | URL, init?: RequestInit) => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        streamController = controller
        init?.signal?.addEventListener('abort', () => {
          controller.error(new DOMException('Aborted', 'AbortError'))
        })
      }
    })
    return new Response(body, { headers: { 'Content-Type': 'application/x-ndjson' } })
  }) as typeof fetch)
  const encoder = new TextEncoder()
  const settle = () => new Promise((resolve) => setTimeout(resolve, 10))
  return {
    enqueue: (line: Record<string, string>) =>
      streamController.enqueue(encoder.encode(JSON.stringify(line) + '\n')),
    // Feed one line and let React render it.
    feed: async (line: Record<string, string>) => {
      await act(async () => {
        streamController.enqueue(encoder.encode(JSON.stringify(line) + '\n'))
        await settle()
      })
    },
    end: async () => {
      await act(async () => {
        streamController.close()
        await settle()
      })
    },
    settle
  }
}

describe('stop persistence', () => {
  test('stop persists every chunk received before it, even ones React has not rendered yet', async () => {
    const { enqueue, feed, settle } = openStream()

    renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
    await send()
    await feed({ response: 'First chunk. ' })

    // The second chunk reaches the session but the Stop click lands before
    // React re-renders, so the rendered message still lacks it.
    await act(async () => {
      enqueue({ response: 'Second chunk $x^' })
      await settle()
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    })

    const saved = persistedAssistant()
    expect(saved.isAborted).toBe(true)
    expect(saved.content).toBe('First chunk. Second chunk $x^')
    // Stopped inside a formula: the text is final, so formulas earlier in
    // the answer are not left unrendered waiting for it.
    expect(saved.latexRendered).toBe(true)
  })
})

describe('LaTeX rendering gate', () => {
  test('follows the text being streamed, and opens once the stream ends', async () => {
    const latexGate = () =>
      document.querySelector('[data-role="assistant"]')?.getAttribute('data-latex')
    const { feed, end } = openStream()
    renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
    await send()

    // A price in the reasoning is one unpaired "$" in the whole message; the
    // answer's own formula is complete.
    await feed({ response: '<think>indexing costs $6-7</think>' })
    await feed({ response: 'Area is $x^2$. ' })
    expect(latexGate()).toBe('true')

    // A formula still being written in the answer holds rendering back.
    await feed({ response: 'Volume is $x^' })
    expect(latexGate()).toBe('false')

    // The stream ends there: nothing more can complete it, so the gate opens.
    await end()
    expect(latexGate()).toBe('true')
    expect(persistedAssistant().latexRendered).toBe(true)
  })
})

describe('final render', () => {
  test('finalization reaches the rendered message, not only the saved one', async () => {
    // A stream that ends inside a think block: only finalization clears the
    // thinking state, after the last chunk was rendered.
    streamLines = [{ response: '<think>unfinished reasoning' }]
    renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
    await send()

    expect(persistedAssistant().isThinking).toBe(false)
    expect(screen.queryAllByText('Thinking...')).toHaveLength(0)
  })
})
