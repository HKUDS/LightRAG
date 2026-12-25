import { readFileSync } from 'fs'
import { join } from 'path'
import { describe, expect, test } from 'bun:test'

const lock = readFileSync(join(import.meta.dir, '../bun.lock'), 'utf8')

/** Install paths of the locked packages: `name` for the shared top-level copy,
 *  `parent/name` for a copy nested under a package that pins another version. */
const installPaths = Array.from(lock.matchAll(/^ {4}"([^"]+)": \[/gm), (match) => match[1])

/**
 * Radix keeps the stack of open layers in module state of these packages, and
 * its components pin them to exact versions. When a partial bump leaves, say,
 * the dialog and the tooltip on different versions, two copies are installed
 * and neither sees the other's layers: Escape on a tooltip inside a dialog
 * closes the dialog, and a popover inside a dialog cannot be clicked.
 *
 * Fix a failure by moving every @radix-ui package to releases that pin the
 * same version. Copies nested under other packages (cmdk brings its own
 * dialog, which the app does not render) are harmless and not checked.
 */
describe('radix layer packages', () => {
  test.each(['@radix-ui/react-dismissable-layer', '@radix-ui/react-focus-scope'])(
    'all radix components share one copy of %s',
    (name) => {
      expect(installPaths).toContain(name)
      expect(
        installPaths.filter((path) => path.startsWith('@radix-ui/') && path.endsWith(`/${name}`))
      ).toEqual([])
    }
  )
})
