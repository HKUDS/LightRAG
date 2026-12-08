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

// The query the last Send click started; it settles once the answer is final.
let pendingQuery: Promise<unknown> = Promise.resolve()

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
      <button
        disabled={session.isLoading}
        onClick={() => { pendingQuery = session.submitQuery('My question') }}
      >
        Send
      </button>
      <button onClick={session.handleStop}>Stop</button>
      {session.messages.map((message, index) => (
        <div
          key={message.id}
          role={message.isError ? 'alert' : undefined}
          data-role={message.role}
          data-latex={String(message.latexRendered)}
        >
          <ChatMessage
            message={message}
            isQuerying={session.isLoading && index === session.messages.length - 1}
          />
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
//
// Nothing here waits on a clock. The stream buffers nothing (highWaterMark 0),
// so `pull` runs only when the session asks for the next chunk, which it does
// after dispatching every line of the previous one: `consumed` resolves then.
const openStream = () => {
  let streamController!: ReadableStreamDefaultController<Uint8Array>
  let onPull = () => {}
  const nextPull = () => new Promise<void>((resolve) => { onPull = resolve })
  let ready = nextPull()
  fetchSpy.mockImplementation((async (_input: RequestInfo | URL, init?: RequestInit) => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        streamController = controller
        init?.signal?.addEventListener('abort', () => {
          controller.error(new DOMException('Aborted', 'AbortError'))
        })
      },
      pull() {
        onPull()
      }
    }, { highWaterMark: 0 })
    return new Response(body, { headers: { 'Content-Type': 'application/x-ndjson' } })
  }) as typeof fetch)
  const encoder = new TextEncoder()
  // Hand the session one line and resolve once it has dispatched it.
  const enqueue = async (line: Record<string, string>) => {
    await ready
    ready = nextPull()
    streamController.enqueue(encoder.encode(JSON.stringify(line) + '\n'))
    await ready
  }
  return {
    enqueue,
    // Feed one line and let React render it.
    feed: (line: Record<string, string>) => act(() => enqueue(line)),
    end: () => act(async () => {
      await ready
      streamController.close()
      await pendingQuery
    })
  }
}

describe('stop persistence', () => {
  test('stop persists every chunk received before it, even ones React has not rendered yet', async () => {
    const { enqueue, feed } = openStream()

    renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
    await send()
    await feed({ response: 'First chunk. ' })

    // The second chunk reaches the session but the Stop click lands before
    // React re-renders, so the rendered message still lacks it.
    await act(async () => {
      await enqueue({ response: 'Second chunk $x^' })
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
  test('follows the text being streamed, and is open for every final text', async () => {
    // One value per assistant message, in order.
    const latexGates = () =>
      Array.from(document.querySelectorAll('[data-role="assistant"]')).map((element) =>
        element.getAttribute('data-latex')
      )
    // An answer saved with the gate closed, as a stream that ended with an
    // unpaired "$" used to leave it. Restored text is final too.
    const historyStore = createRetrievalHistoryStore(HISTORY_KEY)
    historyStore.getState().setHistory([
      { id: 'saved', role: 'assistant', content: 'Saved $x^2$ at $6', latexRendered: false }
    ])
    const { feed, end } = openStream()
    renderWithProviders(<QuerySession historyStore={historyStore} />)
    expect(latexGates()).toEqual(['true'])
    await send()

    // While thinking, the reasoning is the text being streamed: a price
    // leaves it with an unpaired "$".
    await feed({ response: '<think>indexing costs $6-7' })
    expect(latexGates()).toEqual(['true', 'false'])

    // The answer has started. The price is still one unpaired "$" in the
    // whole message, but the answer's own formula is complete.
    await feed({ response: '</think>Area is $x^2$. ' })
    expect(latexGates()).toEqual(['true', 'true'])

    // A formula still being written in the answer holds rendering back.
    await feed({ response: 'Volume is $x^' })
    expect(latexGates()).toEqual(['true', 'false'])

    // The stream ends there: nothing more can complete it, so the gate opens.
    await end()
    expect(latexGates()).toEqual(['true', 'true'])
    const saved: MessageWithError[] = JSON.parse(localStorage.getItem(HISTORY_KEY)!).state.history
    expect(saved.map((message) => [message.role, message.latexRendered])).toEqual([
      ['assistant', true],
      ['user', undefined],
      ['assistant', true]
    ])
  })
})

describe('final render', () => {
  test('reasoning is neither shown as the answer nor expanded before the answer arrives', async () => {
    const { feed, end } = openStream()
    renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
    await send()

    // The block has closed and the answer has not started: the same state a
    // reasoning-only answer ends in, but this query is still in flight.
    await feed({ response: '<think>the reasoning</think>' })
    expect(screen.queryAllByText('the reasoning')).toHaveLength(0)

    await feed({ response: ANSWER })
    await end()
    expect(screen.queryAllByText(ANSWER)).toHaveLength(1)
    expect(screen.queryAllByText('the reasoning')).toHaveLength(0)
  })

  // A stream that leaves no answer text: ending inside a think block, or
  // closing it and stopping there (reasoning used up the token budget).
  for (const [name, response] of [
    ['inside an unclosed think block', '<think>unfinished reasoning'],
    ['after a think block with no answer', '<think>unfinished reasoning</think>']
  ]) {
    test(`finalization reaches the rendered message when the stream ends ${name}`, async () => {
      // Only finalization clears the thinking state or the display text,
      // after the last chunk was rendered.
      streamLines = [{ response }]
      renderWithProviders(<QuerySession historyStore={createRetrievalHistoryStore(HISTORY_KEY)} />)
      await send()

      expect(persistedAssistant().isThinking).toBe(false)
      expect(screen.queryAllByText('Thinking...')).toHaveLength(0)
      // The block is finalized, not hidden: the reasoning is shown expanded,
      // since the message has no other text.
      expect(typeof persistedAssistant().thinkingTime).toBe('number')
      expect(screen.queryAllByText('unfinished reasoning')).toHaveLength(1)
    })
  }
})
