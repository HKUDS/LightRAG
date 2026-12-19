/**
 * Path prefix normalization utilities.
 *
 * Used by both the React source (where Vite statically replaces
 * `import.meta.env.VITE_*`) and `vite.config.ts` (where the config is loaded
 * by Node and only `loadEnv()` is reliable for reading user env vars).
 *
 * Keep this module dependency-free so it can be imported from `vite.config.ts`
 * without dragging in `@/...` path aliases or React/UI types.
 */

/**
 * Normalize an API path prefix used as `axios.baseURL` and as a string-concat
 * prefix in `fetch(`${prefix}/path`)` and iframe `src`.
 *
 * - Empty / undefined / all-slashes → "" (avoids producing `//path` which
 *   fetch interprets as a protocol-relative URL pointing at host "path").
 * - Repeated leading slashes collapse to one for the same reason:
 *   `//site01` is already protocol-relative before anything is appended.
 * - Always returns either "" or a string with exactly one leading "/" and
 *   no trailing "/".
 */
export function normalizeApiPrefix(value: string | undefined | null): string {
  if (!value) return ''
  const core = value.trim().replace(/^\/+|\/+$/g, '')
  return core ? '/' + core : ''
}

/**
 * Normalize a WebUI mount path used as Vite's `base` option and as `<a href>`.
 *
 * Vite requires `base` to end with "/", and serving via `<a href={prefix}>`
 * also avoids a 307 redirect when the value already ends with "/".
 *
 * - Empty / undefined / all-slashes → fallback (default `/webui`) with
 *   trailing "/".
 * - Always returns a value with exactly one leading "/" (a repeated
 *   leading slash would make an `<a href>` protocol-relative) and exactly
 *   one trailing "/".
 */
export function normalizeWebuiPrefix(
  value: string | undefined | null,
  fallback = '/webui'
): string {
  const core = (value ?? '').trim().replace(/^\/+|\/+$/g, '')
  const candidate = core || fallback.trim().replace(/^\/+|\/+$/g, '')
  return candidate ? '/' + candidate + '/' : '/'
}


/**
 * `href` for "go to THIS entry's own root", given the document's pathname.
 *
 * Production serves each entry as a directory index (`/webui/` → index.html,
 * `/workspace/` → workspace.html), where a plain `./` is exactly right. The
 * Vite dev server has no such mounts: an entry is a plain file, so the
 * workspace entry lives at `/workspace.html` and `./` there resolves to `/`
 * — which serves the ADMIN index.html. Clicking the workspace brand in
 * development would silently switch products.
 *
 * Anchoring on the document's own filename when the URL names one keeps the
 * link inside the entry under both layouts (and under the explicit
 * same-entry filenames the production mounts still allow).
 */
export function entryHomeHref(pathname: string | undefined | null): string {
  const path = pathname ?? ''
  const file = path.slice(path.lastIndexOf('/') + 1)
  return file.toLowerCase().endsWith('.html') ? file : './'
}
