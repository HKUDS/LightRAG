import { expect, test } from 'bun:test'
import { act, fireEvent, screen, within } from '@testing-library/react'

import Settings from '@/components/graph/Settings'
import { useSettingsStore } from '@/stores/settings'
import { renderWithProviders } from '@/test/render'

test('reset restores the initial edge size range', async () => {
  const { minEdgeSize, maxEdgeSize } = useSettingsStore.getInitialState()
  const previous = useSettingsStore.getState()
  try {
    useSettingsStore.setState({ minEdgeSize: 2, maxEdgeSize: 6 })
    renderWithProviders(<Settings />)
    fireEvent.click(screen.getByRole('button'))
    const max = await screen.findByDisplayValue('6')
    fireEvent.click(within(max.parentElement!).getByTitle('Reset to default'))
    expect(useSettingsStore.getState()).toMatchObject({ minEdgeSize, maxEdgeSize })
  } finally {
    act(() => useSettingsStore.setState(previous))
  }
})
