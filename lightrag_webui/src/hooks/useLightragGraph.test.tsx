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
})
