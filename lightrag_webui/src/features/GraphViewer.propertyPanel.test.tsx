import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, mock, test } from 'bun:test'
import { act, cleanup, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'

import { captureProcessState, restoreProcessState, type ProcessStateSnapshot } from '@/test/processState'
import { renderWithProviders } from '@/test/render'

/**
 * Sigma needs WebGL, which the test DOM does not have. Only the container that
 * creates the sigma instance is replaced: it hands its children an instance
 * that draws nothing, so everything GraphViewer puts inside it is the real one.
 * GraphViewer can only be imported while the WebGL constants are faked, so it
 * and the stores it shares with this test are all imported after the mock. The
 * real module is restored in afterAll.
 */
let realSigma: typeof import('@react-sigma/core')
let GraphViewer: typeof import('./GraphViewer').default
let useGraphStore: typeof import('@/stores/graph').useGraphStore
let useSettingsStore: typeof import('@/stores/settings').useSettingsStore
let setAxiosAdapter: typeof import('@/api/lightrag').__setAxiosAdapterForTests

// Any method that is not listed does nothing.
const silent = (known: object = {}) => new Proxy(known, {
  get: (target, key) => Reflect.has(target, key) ? Reflect.get(target, key) : () => undefined
}) as any
const camera = silent()
const mouse = silent()
const sigma = silent({
  getCamera: () => camera,
  getMouseCaptor: () => mouse,
  getGraph: () => useGraphStore.getState().sigmaGraph
})

beforeAll(async () => {
  // Sigma reads these constants when its module is evaluated. Do not leave a
  // fake WebGL context in the process.
  const glNames = ['WebGLRenderingContext', 'WebGL2RenderingContext']
  const descriptors = glNames.map((name) => Object.getOwnPropertyDescriptor(globalThis, name))
  for (const name of glNames) Object.defineProperty(globalThis, name, { configurable: true, value: {
    BOOL: 35670, BYTE: 5120, UNSIGNED_BYTE: 5121, SHORT: 5122,
    UNSIGNED_SHORT: 5123, INT: 5124, UNSIGNED_INT: 5125, FLOAT: 5126
  } })
  try {
    realSigma = { ...(await import('@react-sigma/core')) }
    mock.module('@react-sigma/core', () => ({
      ...realSigma,
      SigmaContainer: ({ children }: { children: ReactNode }) => (
        <realSigma.SigmaProvider value={{ sigma, container: document.body }}>
          {children}
        </realSigma.SigmaProvider>
      )
    }))
    GraphViewer = (await import('./GraphViewer')).default
    ;({ useGraphStore } = await import('@/stores/graph'))
    ;({ useSettingsStore } = await import('@/stores/settings'))
    ;({ __setAxiosAdapterForTests: setAxiosAdapter } = await import('@/api/lightrag'))
  } finally {
    glNames.forEach((name, i) => {
      if (descriptors[i]) Object.defineProperty(globalThis, name, descriptors[i]!)
      else Reflect.deleteProperty(globalThis, name)
    })
  }
}, 30000)

afterAll(() => {
  mock.module('@react-sigma/core', () => realSigma)
})

let snapshot: ProcessStateSnapshot
let graphRequests: string[]

beforeEach(() => {
  snapshot = captureProcessState([useGraphStore, useSettingsStore])
  graphRequests = []
  setAxiosAdapter(async (config: any) => {
    const isGraph = config.url.startsWith('/graphs?')
    if (isGraph) graphRequests.push(new URLSearchParams(config.url.split('?')[1]).get('label')!)
    const data = isGraph
      ? { nodes: [{ id: 'n1', labels: ['Alpha'], properties: { entity_id: 'Alpha' } }], edges: [] }
      : []
    return { data, status: 200, statusText: 'OK', headers: {}, config }
  })
})

afterEach(() => {
  cleanup()
  setAxiosAdapter(undefined)
  restoreProcessState([useGraphStore, useSettingsStore], snapshot)
})

const loadedNodes = () => useGraphStore.getState().rawGraph?.nodes.map((node) => node.id) ?? null
const pickLabel = (label: string) => act(() => {
  useSettingsStore.getState().setQueryLabel(label)
  useGraphStore.getState().setGraphDataFetchAttempted(false)
})

describe('GraphViewer with the property panel hidden', () => {
  beforeEach(async () => {
    act(() => { useSettingsStore.setState({ showPropertyPanel: false }) })
    pickLabel('Alpha')
    renderWithProviders(<GraphViewer />)
    await waitFor(() => expect(loadedNodes()).toEqual(['n1']))
  })

  test('picking another label loads that graph', async () => {
    pickLabel('Beta')
    await waitFor(() => expect(graphRequests).toEqual(['Alpha', 'Beta']))
  })

  test('showing the panel again describes the selected node without reloading the graph', async () => {
    act(() => { useGraphStore.getState().setSelectedNode('n1') })
    expect(screen.queryAllByRole('heading', { name: 'Node' })).toHaveLength(0)

    act(() => { useSettingsStore.setState({ showPropertyPanel: true }) })
    await screen.findByRole('heading', { name: 'Node' })
    expect(graphRequests).toEqual(['Alpha'])
  })
})
