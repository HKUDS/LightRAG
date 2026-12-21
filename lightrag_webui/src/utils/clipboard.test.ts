/// <reference types="bun" />
import { afterEach, describe, expect, test } from 'bun:test'
import { copyToClipboard } from './clipboard'

const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
const originalExecCommand = document.execCommand

afterEach(() => {
  if (originalNavigator) {
    Object.defineProperty(globalThis, 'navigator', originalNavigator)
  }
  document.execCommand = originalExecCommand
})

describe('copyToClipboard', () => {
  test('reports failure when the clipboard API and execCommand both fail', async () => {
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        clipboard: {
          writeText: async () => {
            throw new Error('permission denied')
          }
        }
      }
    })
    document.execCommand = () => false

    const result = await copyToClipboard('text that never reaches the clipboard')

    expect(result.success).toBe(false)
    expect(result.method).toBe('fallback')
  })
})
