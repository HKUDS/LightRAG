/**
 * The text a screen reader should speak for one rendered message bubble, as
 * one string per block (paragraph, list item, heading, table row, code line).
 *
 * Read from the RENDERED bubble rather than the markdown source, so the
 * announcement carries no markup ("asterisk asterisk", table pipes) and
 * matches what a sighted user sees. Skipped on the way:
 *
 * - `aria-hidden="true"` subtrees — KaTeX paints every formula twice (MathML
 *   for assistive tech, an aria-hidden HTML copy for the eye);
 * - `<annotation>` — the TeX source KaTeX embeds in that MathML;
 * - `[data-announce="off"]` — bubble chrome that is not the answer (timings,
 *   the collapsed reasoning block);
 * - buttons and SVG (icons, rendered diagrams).
 */

const BLOCK_TAGS = new Set([
  'ADDRESS', 'ARTICLE', 'ASIDE', 'BLOCKQUOTE', 'BR', 'DD', 'DETAILS', 'DIV',
  'DL', 'DT', 'FIGCAPTION', 'FIGURE', 'FOOTER', 'H1', 'H2', 'H3', 'H4', 'H5',
  'H6', 'HEADER', 'HR', 'LI', 'OL', 'P', 'PRE', 'SECTION', 'SUMMARY', 'TABLE',
  'TR', 'UL'
])
// Cells of one row are read as one line; keep them from running together.
const CELL_TAGS = new Set(['TD', 'TH'])
const SKIPPED_TAGS = new Set(['ANNOTATION', 'BUTTON', 'SCRIPT', 'STYLE', 'SVG'])

const isSkipped = (element: Element): boolean =>
  SKIPPED_TAGS.has(element.tagName.toUpperCase()) ||
  element.getAttribute('aria-hidden') === 'true' ||
  element.getAttribute('data-announce') === 'off'

const collect = (node: Node, out: string[]): void => {
  if (node.nodeType === Node.TEXT_NODE) {
    out.push(node.textContent ?? '')
    return
  }
  if (node.nodeType !== Node.ELEMENT_NODE) return
  const element = node as Element
  if (isSkipped(element)) return
  const tag = element.tagName.toUpperCase()
  const boundary = BLOCK_TAGS.has(tag) ? '\n' : CELL_TAGS.has(tag) ? ' ' : ''
  out.push(boundary)
  element.childNodes.forEach((child) => collect(child, out))
  out.push(boundary)
}

export const announcementLines = (bubble: Element): string[] => {
  const parts: string[] = []
  collect(bubble, parts)
  return parts
    .join('')
    .split('\n')
    .map((line) => line.replace(/\s+/g, ' ').trim())
    .filter((line) => line !== '')
}
