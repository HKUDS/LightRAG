import { afterEach, expect, spyOn, test } from 'bun:test'
import { cleanup, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import * as api from '@/api/lightrag'
import GraphLabels from '@/components/graph/GraphLabels'
import PropertiesView from '@/components/graph/PropertiesView'
import { useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'
import { renderWithProviders } from '@/test/render'
import { SearchHistoryManager } from '@/utils/SearchHistoryManager'

const graphBefore = useGraphStore.getState()
const settingsBefore = useSettingsStore.getState()

afterEach(() => {
  cleanup()
  useGraphStore.setState(graphBefore)
  useSettingsStore.setState(settingsBefore)
  SearchHistoryManager.clearHistory()
})

test('keeps the empty graph placeholder after the selected label returns no nodes', async () => {
  const missing = 'Missing entity'
  const present = 'Present entity'
  const queryGraphs = spyOn(api, 'queryGraphs').mockImplementation(async (label) => ({
    nodes: label === missing ? [] : [{ id: present, labels: [present], properties: {} }],
    edges: []
  }))

  try {
    SearchHistoryManager.addToHistory(missing)
    SearchHistoryManager.addToHistory(present)
    useSettingsStore.setState({ queryLabel: present, graphQueryMaxDepth: 3, graphMaxNodes: 100 })
    useGraphStore.getState().setGraphDataFetchAttempted(false)
    renderWithProviders(<><GraphLabels /><PropertiesView /></>)

    const user = userEvent.setup()
    const pickLabel = async (label: string) => {
      await user.click(screen.getByRole('combobox', { name: 'Search node name' }))
      await user.click(await within(screen.getByRole('listbox')).findByText(label))
    }

    await waitFor(() => expect(useGraphStore.getState().sigmaGraph?.nodes()).toEqual([present]))
    await pickLabel(missing)

    expect(queryGraphs.mock.calls).toEqual([[present, 3, 100], [missing, 3, 100]])
    expect(useSettingsStore.getState().queryLabel).toBe('')
    const empty = useGraphStore.getState()
    expect(empty.isFetching).toBe(false)
    expect(empty.graphIsEmpty).toBe(true)
    expect(empty.sigmaGraph?.nodes()).toEqual(['empty-graph-node'])
    expect(empty.rawGraph).toBe(null)
    expect([empty.graphNodeCount, empty.graphEdgeCount]).toEqual([0, 0])

    await pickLabel(present)

    expect(queryGraphs.mock.calls).toEqual([[present, 3, 100], [missing, 3, 100], [present, 3, 100]])
    expect(useSettingsStore.getState().queryLabel).toBe(present)
    const loaded = useGraphStore.getState()
    expect(loaded.isFetching).toBe(false)
    expect(loaded.graphIsEmpty).toBe(false)
    expect(loaded.sigmaGraph?.nodes()).toEqual([present])
    expect(loaded.rawGraph?.getNode(present)?.id).toBe(present)
    expect([loaded.graphNodeCount, loaded.graphEdgeCount]).toEqual([1, 0])
  } finally {
    queryGraphs.mockRestore()
  }
})
