import { afterEach, beforeAll, describe, expect, mock, test } from 'bun:test'
import { act, cleanup, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { UndirectedGraph } from 'graphology'

import { renderWithProviders } from '@/test/render'

// Importing @react-sigma/graph-search loads sigma, which needs WebGL, so the
// real module cannot be loaded here (or restored afterwards). Only EdgeById comes
// from it, and node results never render that. The component and the store are
// imported together after the mock, so they share one instance.
let GraphSearch: typeof import('./GraphSearch').default
let RawGraph: typeof import('@/stores/graph').RawGraph
let useGraphStore: typeof import('@/stores/graph').useGraphStore

beforeAll(async () => {
  mock.module('@react-sigma/graph-search', () => ({ EdgeById: () => null }))
  GraphSearch = (await import('./GraphSearch')).default
  ;({ RawGraph, useGraphStore } = await import('@/stores/graph'))
})

const seedGraph = (nodes: ReadonlyArray<readonly [id: string, name: string]>) => {
  const rawGraph = new RawGraph()
  const sigmaGraph = new UndirectedGraph()
  nodes.forEach(([id, name], index) => {
    rawGraph.nodes.push({
      id, labels: [name], properties: { entity_id: name },
      size: 10, x: 0, y: 0, color: '#000', degree: 0
    })
    rawGraph.nodeIdMap[id] = index
    sigmaGraph.addNode(id, { label: name, color: '#000', size: 10, x: 0, y: 0 })
  })
  useGraphStore.getState().setRawGraph(rawGraph)
  useGraphStore.getState().setSigmaGraph(sigmaGraph as never)
}

afterEach(() => {
  cleanup()
  act(() => useGraphStore.getState().reset())
})

describe('GraphSearch after an entity rename', () => {
  // Backends that key nodes by entity name replace the node; the others keep
  // the node id and only change its label.
  test.each([
    ['the entity name', 'Acme'],
    ['an internal id', '42']
  ] as const)('finds the node by its new name only when its id is %s', async (_idKind, nodeId) => {
    seedGraph([[nodeId, 'Acme'], ['Initech', 'Initech']])
    renderWithProviders(<GraphSearch onChange={() => {}} />)
    await act(() => useGraphStore.getState().updateNodeAndSelect(nodeId, 'Acme', 'entity_id', 'Globex'))

    const user = userEvent.setup()
    const input = screen.getByRole('combobox')
    // The input is debounced, so the previous rows stay up for a moment. Each
    // search expects different rows from the one before it.
    for (const [query, found] of [
      ['Initech', ['Initech']],
      ['Globex', ['Globex']],
      ['Acme', []]
    ] as const) {
      await user.clear(input)
      await user.type(input, query)
      await waitFor(() => expect([
        query, screen.queryAllByRole('option').map((option) => option.textContent)
      ]).toEqual([query, [...found]]))
    }
  })
})
