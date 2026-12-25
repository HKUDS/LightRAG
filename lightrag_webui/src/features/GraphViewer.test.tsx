import { afterEach, beforeAll, beforeEach, describe, expect, test } from 'bun:test'
import { cleanup, screen } from '@testing-library/react'
import type { ComponentType } from 'react'

import { renderWithProviders } from '@/test/render'

/**
 * sigma throws `Cannot read properties of null (reading 'blendFunc')` while
 * rendering when the browser cannot create a WebGL context (hardware
 * acceleration off, GPU-less VM). The panel must say what to change instead of
 * showing that raw error.
 */
describe('GraphViewer without WebGL', () => {
  let GraphViewer: ComponentType
  const realGetContext = HTMLCanvasElement.prototype.getContext

  beforeAll(async () => {
    // sigma reads these constants while its module evaluates; no graph is drawn
    // in this test. Restore the globals so no fake WebGL context stays behind.
    const glNames = ['WebGLRenderingContext', 'WebGL2RenderingContext']
    const descriptors = glNames.map((name) => Object.getOwnPropertyDescriptor(globalThis, name))
    for (const name of glNames) {
      Object.defineProperty(globalThis, name, {
        configurable: true,
        value: {
          BOOL: 35670, BYTE: 5120, UNSIGNED_BYTE: 5121, SHORT: 5122,
          UNSIGNED_SHORT: 5123, INT: 5124, UNSIGNED_INT: 5125, FLOAT: 5126
        }
      })
    }
    try {
      GraphViewer = (await import('./GraphViewer')).default
    } finally {
      glNames.forEach((name, i) => {
        if (descriptors[i]) Object.defineProperty(globalThis, name, descriptors[i]!)
        else Reflect.deleteProperty(globalThis, name)
      })
    }
  }, 30000)

  beforeEach(() => {
    // Both contexts sigma asks for (webgl2, then webgl) come back empty.
    HTMLCanvasElement.prototype.getContext = (() => null) as typeof realGetContext
  })

  afterEach(() => {
    cleanup()
    HTMLCanvasElement.prototype.getContext = realGetContext
  })

  test('shows the hardware acceleration hint and draws no graph canvas', () => {
    renderWithProviders(<GraphViewer />)

    expect(screen.getByRole('alert')).toHaveTextContent('Graph view needs WebGL')
    expect(screen.getByRole('alert')).toHaveTextContent('hardware acceleration')
    expect(document.querySelectorAll('canvas')).toHaveLength(0)
  })
})
