/// <reference types="bun" />
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, jest, mock, test } from 'bun:test'
import { readFileSync } from 'fs'
import { join } from 'path'
import type { ComponentType } from 'react'
import { act, cleanup } from '@testing-library/react'
import type { Window as HappyDomWindow } from 'happy-dom'

import { renderWithProviders } from '@/test/render'
import { relativePath, sourceFiles } from '@/test/sourceScan'
import { useSettingsStore } from '@/stores/settings'
import type { MessageWithError } from '@/types/retrieval'

/**
 * Mermaid is loaded on demand (`mermaidLoader.ts`) so it stays out of the
 * workspace entry's first-load closure. That introduces a failure mode a
 * static import could not have: the renderer itself can fail to arrive (a
 * deploy invalidates the hashed chunk mid-session, an offline tab, a flaky
 * network).
 *
 * The load-failure branch must therefore write something VISIBLE into the
 * container, exactly like the two render-failure branches beside it — a bare
 * `return` there is a permanently blank gap, not a transient glitch: the
 * container is still empty at that point, nothing retries once the message
 * settles, and the plain-text fallback in the render body only runs while
 * `renderAsDiagram` is false.
 *
 * The LOADER is stubbed here, never the `mermaid` package. Bun's module-mock
 * registry is process-wide and a module mock cannot be undone, so mocking
 * `mermaid` itself would hand every later file this file's stub, and a
 * rejecting mock of it only registers while nothing in the process has loaded
 * mermaid yet — which this file cannot guarantee about the files before it.
 * Stubbing the one-function loader is order-independent and restored exactly
 * in `afterAll`.
 */

const DIAGRAM = 'graph TD;\n  A-->B;'
const LOAD_ERROR = 'Loading chunk mermaid-a1b2c3 failed'

let ChatMessage: ComponentType<{ message: MessageWithError; isQuerying?: boolean }>
let realLoaderModule: Record<string, unknown>
let consoleErrors: unknown[][]
let originalConsoleError: typeof console.error

/** Point the loader at `outcome` for the next render. */
const stubLoader = (outcome: () => Promise<unknown>): void => {
  mock.module('./mermaidLoader', () => ({ ...realLoaderModule, loadMermaid: outcome }))
}

const rejectingLoader = () => () => Promise.reject(new Error(LOAD_ERROR))

const workingLoader = (mermaid: Record<string, unknown>) => () => Promise.resolve(mermaid)

/**
 * A loader parked mid-flight, so a test can observe the window between the
 * effect calling it and the module arriving. `settle` hands over the mermaid
 * stub the component then uses.
 */
const pendingLoader = (): { loader: () => Promise<unknown>; settle: (mermaid: Record<string, unknown>) => void } => {
  let release: (mermaid: Record<string, unknown>) => void = () => {}
  const pending = new Promise<unknown>((resolve) => {
    release = resolve
  })
  return { loader: () => pending, settle: release }
}

beforeAll(async () => {
  realLoaderModule = { ...(await import('./mermaidLoader')) }
  stubLoader(rejectingLoader())

  // Dynamic and AFTER the stub, so ChatMessage binds the stubbed loader.
  ChatMessage = (await import('./ChatMessage')).ChatMessage
})

afterAll(() => {
  mock.module('./mermaidLoader', () => realLoaderModule)
})

beforeEach(() => {
  consoleErrors = []
  originalConsoleError = console.error
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args)
  }
})

afterEach(() => {
  cleanup()
  console.error = originalConsoleError
})

const diagramMessage = (): MessageWithError =>
  ({
    id: 'a1',
    role: 'assistant',
    content: '```mermaid\n' + DIAGRAM + '\n```',
    // The stream has finished, so the block renders as a diagram rather than
    // as plain text. This is the state in which the container is JS-filled.
    mermaidRendered: true
  }) as MessageWithError

const container = (): HTMLElement => {
  const element = document.querySelector<HTMLElement>('.mermaid-diagram-container')
  if (!element) throw new Error('no mermaid diagram container was rendered')
  return element
}

/**
 * The effect debounces by 300 ms before it even starts loading; every loader
 * here settles in a microtask, so a 50 ms margin is enough.
 */
const settleDiagram = async (): Promise<void> => {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 350))
  })
}

const renderDiagram = (): void => {
  renderWithProviders(<ChatMessage message={diagramMessage()} />)
}

describe('mermaid renderer fails to load', () => {
  beforeEach(() => {
    stubLoader(rejectingLoader())
  })

  test('the container stays empty until the renderer actually arrives', async () => {
    // The premise of the whole fix, and the reason a bare `return` in the
    // load-failure branch is a permanent blank gap rather than a glitch:
    // NOTHING has been put in the container by the time the load can fail.
    // With `renderAsDiagram` true the render body returns an empty div, and
    // the effect writes its loading indicator only AFTER `await loadMermaid()`
    // resolves — so the failure branch has no spinner to replace and an empty
    // container to leave behind.
    //
    // Waiting a fixed 50 ms would assert none of that: 50 ms is inside the
    // effect's own 300 ms debounce, so it observes a component that has not
    // started, and moving the loading write to before the await would keep it
    // green. Park the LOADER instead and wait well past the debounce, so what
    // is being observed is the effect suspended on the import.
    const { loader, settle } = pendingLoader()
    stubLoader(loader)

    renderDiagram()
    await settleDiagram()

    expect(container().innerHTML).toBe('')

    // And the emptiness above is a real window rather than a component that
    // never ran: releasing the same loader fills the container.
    await act(async () => {
      settle({
        initialize: () => {},
        render: async () => ({ svg: '<svg data-testid="late"></svg>' })
      })
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
    expect(container().innerHTML).toContain('data-testid="late"')
  })

  test('the failure is written into the container, with the diagram source', async () => {
    renderDiagram()
    await settleDiagram()

    const text = container().textContent ?? ''
    expect(text).toContain('Mermaid renderer failed to load')
    expect(text).toContain(LOAD_ERROR)
    // Without the echo the user sees an error with no way to recover the
    // content: the plain-text branch is unreachable while renderAsDiagram holds.
    expect(text).toContain('Content:')
    expect(text).toContain('A-->B;')
    // And it is the ONLY thing in the container.
    expect(container().children).toHaveLength(1)

    // It is logged for the operator too.
    expect(
      consoleErrors.some((args) => String(args[0]).includes('Failed to load mermaid'))
    ).toBe(true)
  })
})

describe('mermaid renderer loads but the diagram does not', () => {
  test('a rejected render surfaces the reason and the source', async () => {
    stubLoader(
      workingLoader({
        initialize: () => {},
        render: () => Promise.reject(new Error('Parse error on line 2'))
      })
    )

    renderDiagram()
    await settleDiagram()

    const text = container().textContent ?? ''
    expect(text).toContain('Mermaid diagram error')
    expect(text).toContain('Parse error on line 2')
    expect(text).toContain('A-->B;')
  })

  test('a throwing setup surfaces the reason', async () => {
    stubLoader(
      workingLoader({
        initialize: () => {
          throw new Error('unsupported theme')
        },
        render: async () => ({ svg: '' })
      })
    )

    renderDiagram()
    await settleDiagram()

    // The third failure path. Consistency is the actual invariant here: the
    // load path was once the only one that logged and gave up silently.
    expect(container().textContent ?? '').toContain('unsupported theme')
  })

  test('a successful render replaces the container with the diagram', async () => {
    stubLoader(
      workingLoader({
        initialize: () => {},
        render: async () => ({ svg: '<svg data-testid="diagram"><title>A to B</title></svg>' })
      })
    )

    renderDiagram()
    await settleDiagram()

    // Proves the failure assertions above are not vacuous — this component
    // really does fill the container when the renderer works.
    expect(container().innerHTML).toContain('data-testid="diagram"')
    expect(container().textContent ?? '').not.toContain('failed to load')
  })
})

describe('every diagram type reaches mermaid as it was written', () => {
  let sources: string[]

  beforeEach(() => {
    sources = []
    stubLoader(
      workingLoader({
        initialize: () => {},
        render: async (_id: string, source: string) => {
          sources.push(source)
          return { svg: '<svg data-testid="rendered-diagram"></svg>' }
        }
      })
    )
  })

  const answer = (content: string, isQuerying = false) => (
    <ChatMessage message={{ ...diagramMessage(), content }} isQuerying={isQuerying} />
  )
  const fence = (source: string) => '```mermaid\n' + source + '\n```'

  test.each([
    ['mindmap', 'mindmap', 'mindmap\n  Root\n    Leaf'],
    ['timeline', 'timeline', 'timeline\n  2020 : Start'],
    ['gitGraph', 'gitGraph', 'gitGraph\n  commit'],
    ['journey', 'journey', 'journey\n  title Day\n  section Work\n    Tea: 5: Me'],
    ['a leading comment', 'flowchart-v2', '%% a comment comes first\ngraph TD\n  A-->B'],
    ['front matter', 'flowchart-v2', '---\ntitle: Demo\n---\ngraph TD\n  A-->B'],
    ['a subgraph', 'flowchart-v2', 'graph TD\n  subgraph "Group"\n    A-->B\n  end']
  ])('%s', async (_name, type, source) => {
    renderWithProviders(answer(fence(source)))
    await settleDiagram()

    expect(sources).toEqual([source])
    // Mermaid itself accepts what it was given; only the drawing is stubbed.
    const mermaid = (await import('mermaid')).default
    expect((await mermaid.parse(sources[0])).diagramType).toBe(type)
  })

  test('a diagram that is still streaming is not drawn before it is complete', async () => {
    // A finished first diagram sets `mermaidRendered` for the whole message. A
    // half-written second one must not be drawn yet: it shows a parse error,
    // or it draws and then never updates, as a drawn diagram is not redrawn.
    const first = fence(DIAGRAM)
    const second = 'mindmap\n  Root'
    const { rerender } = renderWithProviders(answer(first + '\n\n```mermaid\n' + second, true))
    await settleDiagram()
    expect(sources).toEqual([])

    rerender(answer(first + '\n\n' + fence(second + '\n    Leaf')))
    await settleDiagram()
    expect(sources).toEqual([DIAGRAM, second + '\n    Leaf'])
  })
})

describe('mermaid follows the resolved color scheme', () => {
  // Mermaid bakes its theme into the SVG. A light-theme diagram on the dark
  // message bubble draws its #333 edges on a near-black background, so the
  // arrows vanish. Both tests drive the SETTING, as the user does.
  const device = (window as unknown as HappyDomWindow).happyDOM.settings.device
  const initialScheme = device.prefersColorScheme
  const initialTheme = useSettingsStore.getState().theme

  let themes: string[]
  // While true, renders stay pending until `releaseRender` is called.
  let holdRenders: boolean
  let releaseRender: () => void

  /** Records every theme mermaid is initialized with and echoes it in the SVG. */
  const recordingMermaid = () => {
    let current = ''
    return {
      initialize: (config: { theme?: string }) => {
        current = String(config.theme)
        themes.push(current)
      },
      render: () => {
        const result = { svg: `<svg data-theme="${current}"></svg>` }
        if (!holdRenders) return Promise.resolve(result)
        return new Promise((resolve) => {
          releaseRender = () => resolve(result)
        })
      }
    }
  }

  /**
   * Fires the effect's 300 ms debounce on the fake clock, then lets the
   * stubbed loader and render settle (a few microtask hops, no real time).
   */
  const fireDebounce = async (): Promise<void> => {
    await act(async () => {
      jest.advanceTimersByTime(300)
      for (let i = 0; i < 10; i++) await Promise.resolve()
    })
  }

  beforeEach(() => {
    themes = []
    holdRenders = false
    releaseRender = () => {}
    stubLoader(workingLoader(recordingMermaid()))
    jest.useFakeTimers()
  })

  afterEach(() => {
    jest.useRealTimers()
    device.prefersColorScheme = initialScheme
    useSettingsStore.setState({ theme: initialTheme })
  })

  test('the default system setting on a dark OS renders a dark diagram', async () => {
    // The shipped default. The raw setting is 'system' here, so a
    // `theme === 'dark'` check picked mermaid's light theme on a dark page.
    device.prefersColorScheme = 'dark'
    useSettingsStore.setState({ theme: 'system' })

    renderDiagram()
    await fireDebounce()

    expect(themes).toEqual(['dark'])
    expect(container().innerHTML).toContain('data-theme="dark"')
  })

  test('switching the theme re-renders an already rendered diagram', async () => {
    useSettingsStore.setState({ theme: 'light' })
    renderDiagram()
    await fireDebounce()
    expect(container().innerHTML).toContain('data-theme="default"')

    holdRenders = true
    await act(async () => {
      useSettingsStore.setState({ theme: 'dark' })
    })
    await fireDebounce()
    // The dark render has started but not finished: the old diagram stays up
    // instead of being replaced by a loading spinner.
    expect(themes).toEqual(['default', 'dark'])
    expect(container().innerHTML).toContain('data-theme="default"')

    await act(async () => {
      releaseRender()
      for (let i = 0; i < 10; i++) await Promise.resolve()
    })
    expect(container().innerHTML).toContain('data-theme="dark"')
  })
  test('a diagram sits on the bubble, not on the dark prose <pre>', async () => {
    // The prose plugin paints <pre> gray-800 even in light mode, so a light
    // diagram inside it lost its #333 edges. Code blocks keep their <pre>.
    renderWithProviders(
      <ChatMessage
        message={{
          ...diagramMessage(),
          content: '```mermaid\n' + DIAGRAM + '\n```\n\n```js\nconst a = 1\n```'
        }}
      />
    )
    await fireDebounce()

    expect(container().innerHTML).toContain('data-theme="default"')
    expect(container().closest('pre') !== null).toBe(false)
    expect(document.querySelectorAll('.prose pre').length).toBe(1)
    expect(document.querySelector('.prose pre')?.textContent ?? '').toContain('const a = 1')
  })
})

describe('mermaid failure branches (source-level)', () => {
  test('mermaidLoader is the only module that names the mermaid package', () => {
    // A forbidden import, which is a genuinely source-level property. Two
    // things rest on it: a static `import ... from 'mermaid'` anywhere in the
    // graph would put the renderer in the workspace entry's first-load chunk,
    // and a second dynamic import would be a load path the stub above cannot
    // reach — so a failure there would be untested again.
    /**
     * Comments removed before scanning, string literals respected so a URL's
     * `//` is not mistaken for one. Comments can sit ANYWHERE inside an import
     * — `import(/* webpackChunkName: "mermaid" *\/ 'mermaid')` is the common
     * bundler idiom — and allowing for them position by position inside the
     * pattern would be another form list. Normalising the input instead
     * removes the whole class.
     */
    const withoutComments = (source: string): string => {
      let out = ''
      let quote: string | null = null

      for (let i = 0; i < source.length; i++) {
        const char = source[i]

        if (quote) {
          out += char
          if (char === '\\') {
            out += source[i + 1] ?? ''
            i += 1
          } else if (char === quote) {
            quote = null
          }
          continue
        }

        if (char === '\'' || char === '"' || char === '`') {
          quote = char
          out += char
          continue
        }

        if (char === '/' && source[i + 1] === '/') {
          const end = source.indexOf('\n', i)
          i = end < 0 ? source.length : end - 1
          continue
        }

        if (char === '/' && source[i + 1] === '*') {
          const end = source.indexOf('*/', i + 2)
          i = end < 0 ? source.length : end + 1
          // Keep a separator so `import/*x*/(` does not become `import(`
          // glued to whatever preceded it.
          out += ' '
          continue
        }

        out += char
      }

      return out
    }

    // Matched by SPECIFIER, not by import form. The form-by-form version of
    // this guard is how `harnessIsolation.test.ts` first went wrong: it looked
    // for `from '…'` and let a bare side-effect `import '…'` — just as capable
    // of pulling the package into the first-load chunk — straight through.
    const importSpecifiers = (source: string): string[] =>
      [
        ...source.matchAll(
          /(?:\bfrom\s*|\bimport\s*|\bimport\s*\(\s*|\brequire\s*\(\s*)(['"`])([^'"`]+)\1/g
        )
      ].map((match) => match[2])

    const namesMermaid = (specifier: string): boolean =>
      specifier === 'mermaid' || specifier.startsWith('mermaid/')

    // `relativePath` returns the `/`-separated TAIL on every platform
    // (`@/test/sourceScan`), so the expectation below stays a literal instead
    // of quietly failing on Windows, where `path.join` would report
    // `components\\retrieval\\...`. Only the tail is guaranteed; the absolute
    // root keeps whatever separators `join` gave it, and nothing here reads it.
    const srcDir = join(import.meta.dir, '..', '..')
    const importers = sourceFiles(
      srcDir,
      (path) => /\.tsx?$/.test(path) && !/\.test\.tsx?$/.test(path)
    )
      .filter((file) => importSpecifiers(withoutComments(readFileSync(file, 'utf8'))).some(namesMermaid))
      .map((file) => relativePath(srcDir, file))

    expect(importers).toEqual(['components/retrieval/mermaidLoader.ts'])
  })
})
