/**
 * The pipeline dialog's three position buttons are icon-only: each needs an
 * accessible name and an aria-pressed state so the active position is not
 * color-only. The history is a sliding window that a live region would
 * re-read on every poll, so the log is silent and only the latest message is
 * announced, from a status region.
 */
import { afterAll, afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { cleanup, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import {
  __resetPaginatedDocumentRequestsForTests,
  __setAxiosAdapterForTests
} from '@/api/lightrag'
import PipelineStatusDialog from './PipelineStatusDialog'
import { renderWithProviders } from '@/test/render'

const respond = (config: any, data: unknown) => ({
  data,
  status: 200,
  statusText: 'OK',
  headers: {},
  config
})

const backendAdapter = async (config: any) => {
  const url: string = config.url ?? ''
  if (url.endsWith('/documents/pipeline_status')) {
    return respond(config, {
      busy: true,
      job_name: 'ingest',
      docs: 10,
      batchs: 4,
      cur_batch: 2,
      // Distinct from every history line, so the status region is proven to
      // read latest_message rather than echo the log.
      latest_message: 'batch 2 of 4 running',
      history_messages: ['first line', 'second line']
    })
  }
  return respond(config, {})
}

beforeEach(() => {
  __setAxiosAdapterForTests(backendAdapter)
})

afterEach(() => {
  cleanup()
  __resetPaginatedDocumentRequestsForTests()
})

afterAll(() => {
  __setAxiosAdapterForTests(undefined)
})

describe('PipelineStatusDialog accessibility', () => {
  test('position buttons are named and pressed; the log is silent and the latest message is announced', async () => {
    const user = userEvent.setup()
    renderWithProviders(<PipelineStatusDialog open={true} onOpenChange={() => {}} />)

    const log = await screen.findByRole('log', { name: 'Pipeline Messages:' })
    await waitFor(() => {
      expect(log.textContent).toContain('second line')
    })
    expect(log.getAttribute('aria-live')).toBe('off')
    expect(screen.getByRole('status').textContent).toBe('batch 2 of 4 running')

    const left = screen.getByRole('button', { name: 'Align left' })
    const center = screen.getByRole('button', { name: 'Align center' })
    const right = screen.getByRole('button', { name: 'Align right' })
    expect(left.getAttribute('aria-pressed')).toBe('false')
    expect(center.getAttribute('aria-pressed')).toBe('true')
    expect(right.getAttribute('aria-pressed')).toBe('false')

    await user.click(left)
    expect(left.getAttribute('aria-pressed')).toBe('true')
    expect(center.getAttribute('aria-pressed')).toBe('false')

    await user.click(right)
    expect(right.getAttribute('aria-pressed')).toBe('true')
    expect(left.getAttribute('aria-pressed')).toBe('false')
  })
})
