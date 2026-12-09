/// <reference types="bun" />
import { describe, expect, test } from 'bun:test'
import { readdirSync, readFileSync } from 'fs'
import { join } from 'path'

/**
 * i18next renders a key that no bundle defines as the key itself, so a typo or
 * a forgotten locale entry reaches the user as `panel.section.someKey`. Whether
 * a requested key exists is a property of the source tree, not of one rendered
 * component, so it is checked over the whole tree: every key passed to `t()` as
 * a string literal must be defined in every locale.
 *
 * Keys built at run time (template literals, variables) are out of reach here
 * and stay the business of the component tests that render them.
 */
const srcDir = join(import.meta.dir, '..')
const localesDir = import.meta.dir

const STATIC_KEY = /\bt\(\s*['"]([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)['"]/g
const PLURAL_SUFFIXES = ['_zero', '_one', '_two', '_few', '_many', '_other']

const flatten = (node: Record<string, unknown>, prefix = ''): string[] =>
  Object.entries(node).flatMap(([key, value]) =>
    value !== null && typeof value === 'object'
      ? flatten(value as Record<string, unknown>, `${prefix}${key}.`)
      : [`${prefix}${key}`]
  )

const sourceFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name)
    if (entry.isDirectory()) return sourceFiles(path)
    return /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) ? [path] : []
  })

describe('translation keys', () => {
  test('every key the source requests as a literal is defined in every locale', () => {
    const requested = new Set<string>()
    for (const file of sourceFiles(srcDir)) {
      for (const match of readFileSync(file, 'utf-8').matchAll(STATIC_KEY)) {
        requested.add(match[1])
      }
    }
    // The scan must have reached the components: an empty set passes vacuously.
    expect(requested.has('retrievePanel.querySettings.maxTotalTokensPlaceholder')).toBe(true)
    expect(requested.size).toBeGreaterThan(300)

    const locales = readdirSync(localesDir).filter((name) => name.endsWith('.json'))
    expect(locales.length).toBeGreaterThan(1)

    const missing = locales.flatMap((name) => {
      const defined = new Set(flatten(JSON.parse(readFileSync(join(localesDir, name), 'utf-8'))))
      return [...requested]
        .filter((key) => !defined.has(key) && !PLURAL_SUFFIXES.some((s) => defined.has(key + s)))
        .map((key) => `${name}:${key}`)
    })
    expect(missing.sort()).toEqual([])
  })
})
