import { afterEach, describe, expect, spyOn, test } from 'bun:test'
import { act, cleanup, waitFor } from '@testing-library/react'

import * as api from '@/api/lightrag'
import useLightragGraph from '@/hooks/useLightragGraph'
import { useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'
import { renderWithProviders } from '@/test/render'

const GraphProbe = () => {
  useLightragGraph()
  return null
}

const initialLabel = useSettingsStore.getState().queryLabel

afterEach(() => {
  cleanup()
  act(() => {
    useGraphStore.getState().reset()
    useGraphStore.getState().setGraphDataFetchAttempted(false)
    useSettingsStore.getState().setQueryLabel(initialLabel)
  })
})

describe('useLightragGraph', () => {
  test('an empty graph for the selected label keeps the empty placeholder', async () => {
    const queryGraphs = spyOn(api, 'queryGraphs').mockResolvedValue({ nodes: [], edges: [] })
    try {
      // The state GraphLabels leaves behind when a label is picked.
      act(() => {
        useSettingsStore.getState().setQueryLabel('Alpha')
        useGraphStore.getState().setGraphDataFetchAttempted(false)
      })

      renderWithProviders(<GraphProbe />)

      await waitFor(() => expect(useSettingsStore.getState().queryLabel).toBe(''))
      // Let the effects that react to the cleared label run.
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })

      const state = useGraphStore.getState()
      expect(state.isFetching).toBe(false)
      expect(state.graphIsEmpty).toBe(true)
      expect(state.sigmaGraph?.nodes() ?? []).toEqual(['empty-graph-node'])
      expect([state.graphNodeCount, state.graphEdgeCount]).toEqual([0, 0])
      expect(queryGraphs.mock.calls).toEqual([['Alpha', expect.any(Number), expect.any(Number)]])
    } finally {
      queryGraphs.mockRestore()
    }
  })

  // The merge dialog's "keep current start point" refresh
  // (EditablePropertyRow.handleMergeRefresh) clears the label and restores it.
  // The second round runs after the hook has already handled an empty label.
  test('clearing and restoring the label over a loaded graph reloads it', async () => {
    const queryGraphs = spyOn(api, 'queryGraphs').mockResolvedValue({
      nodes: [{ id: 'n1', labels: ['Alpha'], properties: {} }],
      edges: []
    })
    const loaded = () => useGraphStore.getState().rawGraph?.nodes.map((node) => node.id) ?? null
    const tick = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })
    try {
      act(() => {
        useSettingsStore.getState().setQueryLabel('Alpha')
        useGraphStore.getState().setGraphDataFetchAttempted(false)
      })
      renderWithProviders(<GraphProbe />)
      await waitFor(() => expect(loaded()).toEqual(['n1']))

      for (const round of [1, 2]) {
        act(() => {
          useGraphStore.getState().setGraphDataFetchAttempted(false)
          useSettingsStore.getState().setQueryLabel('')
          useGraphStore.getState().incrementGraphDataVersion()
        })
        await tick()
        expect([round, loaded()]).toEqual([round, null])

        act(() => useSettingsStore.getState().setQueryLabel('Alpha'))
        await waitFor(() => expect([round, loaded()]).toEqual([round, ['n1']]))
        expect(queryGraphs.mock.calls.length).toBe(round + 1)
        expect(useGraphStore.getState().graphIsEmpty).toBe(false)
      }
    } finally {
      queryGraphs.mockRestore()
    }
  })

  // NetworkX, MongoDB and PGTable build edge.id as "source-target", so these two
  // edges share the id "A-B-C".
  test('expanding and editing keep edges that share an id apart', async () => {
    const node = (id: string) => ({ id, labels: [id], properties: {} })
    const edge = (source: string, target: string, keywords: string) => ({
      id: `${source}-${target}`, source, target, type: 'DIRECTED', properties: { keywords }
    })
    const queryGraphs = spyOn(api, 'queryGraphs')
      .mockResolvedValueOnce({ nodes: ['A', 'A-B', 'C'].map(node), edges: [edge('A', 'C', 'original')] })
      .mockResolvedValueOnce({
        nodes: ['A', 'A-B', 'C', 'B-C'].map(node),
        edges: [edge('A', 'B-C', 'first'), edge('A-B', 'C', 'second')]
      })
    const rawEdges = () => (useGraphStore.getState().rawGraph?.edges ?? [])
      .map((e) => [e.source, e.target, e.properties.keywords])
    try {
      act(() => {
        useSettingsStore.getState().setQueryLabel('A')
        useGraphStore.getState().setGraphDataFetchAttempted(false)
      })
      renderWithProviders(<GraphProbe />)
      await waitFor(() => expect(useGraphStore.getState().sigmaGraph?.order).toBe(3))

      act(() => useGraphStore.getState().triggerNodeExpand('A'))
      await waitFor(() => expect(rawEdges()).toEqual([
        ['A', 'C', 'original'], ['A', 'B-C', 'first'], ['A-B', 'C', 'second']
      ]))
      const { sigmaGraph, rawGraph, updateEdgeAndSelect } = useGraphStore.getState()
      expect(sigmaGraph?.size).toBe(3)
      expect(rawGraph?.getNode('C')?.degree).toBe(2)

      const { dynamicId } = rawGraph!.edges[1]
      await act(() => updateEdgeAndSelect(dynamicId, 'A', 'B-C', 'keywords', 'edited'))
      expect(rawEdges()).toEqual([['A', 'C', 'original'], ['A', 'B-C', 'edited'], ['A-B', 'C', 'second']])
      expect(sigmaGraph?.getEdgeAttribute(dynamicId, 'label')).toBe('edited')

      act(() => useGraphStore.getState().triggerNodePrune('A'))
      await waitFor(() => expect(sigmaGraph?.size).toBe(1))
      expect(rawGraph?.getNode('C')?.degree).toBe(1)
    } finally {
      queryGraphs.mockRestore()
    }
  })
})
