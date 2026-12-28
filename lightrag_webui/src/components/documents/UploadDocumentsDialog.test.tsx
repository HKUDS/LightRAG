/**
 * A refused upload has to tell the user why.
 *
 * The fake backend sits at the axios adapter seam, so the real response
 * interceptor builds the error this dialog reads. A stubbed `uploadDocument`
 * would hide it when the two disagree about the shape of that error.
 */
import { afterEach, describe, expect, test } from 'bun:test'
import { cleanup, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import * as api from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import UploadDocumentsDialog from './UploadDocumentsDialog'

const refuseUploads = (status: number, statusText: string, detail: string) =>
  api.__setAxiosAdapterForTests(async (config: any) => {
    if (config.url === '/documents/upload') {
      throw { response: { status, statusText, data: { detail } }, config }
    }
    return { data: {}, status: 200, statusText: 'OK', headers: {}, config }
  })

const fileInput = () => document.querySelector<HTMLInputElement>('input[type=file]')

afterEach(() => {
  api.__setAxiosAdapterForTests(undefined)
  cleanup()
})

describe('UploadDocumentsDialog', () => {
  test.each([
    {
      refusal: 'a name that is already stored',
      status: 409,
      statusText: 'Conflict',
      detail: 'Document storage already contains \'a.txt\' (Status: processed).',
      shown: 'File name already exists in server cache'
    },
    {
      refusal: 'a pipeline that takes no new work',
      status: 409,
      statusText: 'Conflict',
      detail: 'Pipeline is clearing or deleting documents.',
      shown: 'Pipeline is clearing or deleting documents.'
    },
    {
      refusal: 'a file over the size limit',
      status: 413,
      statusText: 'Payload Too Large',
      detail: 'File too large. Maximum size: 100.0MB, uploaded: 120.0MB',
      shown: 'File too large. Maximum size: 100.0MB, uploaded: 120.0MB'
    }
  ])('shows the reason under the file: $refusal', async ({ status, statusText, detail, shown }) => {
    refuseUploads(status, statusText, detail)
    const user = userEvent.setup()
    renderWithProviders(<UploadDocumentsDialog />)

    await user.click(screen.getByRole('button', { name: /upload/i }))
    await waitFor(() => expect(fileInput()?.disabled).toBe(false))
    await user.upload(fileInput()!, new File(['x'], 'a.txt', { type: 'text/plain' }))

    await waitFor(() => expect(screen.queryAllByText(shown)).toHaveLength(1))
  })
})
