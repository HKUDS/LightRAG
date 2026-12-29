import { visit } from 'unist-util-visit'
import type { Plugin } from 'unified'
import type { Root, Text } from 'mdast'

// A footnote id is untrusted answer text: escape it before it lands in the
// raw HTML node below, or an id holding a quote or angle bracket breaks out
// of the href attribute / link text and injects markup of its own (the
// sanitizer downstream strips script and event handlers, but an injected
// ordinary link or element would survive it).
const escapeHtml = (value: string): string =>
  value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')

// Percent-encode the id for the href fragment (spaces, quotes, angle
// brackets); a lone surrogate cannot be encoded, so fall back to the
// HTML-escaped form rather than throwing inside the render.
const footnoteFragment = (id: string): string => {
  try {
    return escapeHtml(encodeURIComponent(id))
  } catch {
    return escapeHtml(id)
  }
}

// Simple footnote plugin for remark - only renders inline citations
export const remarkFootnotes: Plugin<[], Root> = () => {
  return (tree: Root) => {
    // Find footnote references and replace them with inline citations
    visit(tree, 'text', (node: Text, index, parent) => {
      if (!parent || typeof index !== 'number') return

      const text = node.value
      const footnoteRegex = /\[\^([^\]]+)\]/g
      let match
      const replacements: any[] = []
      let lastIndex = 0

      while ((match = footnoteRegex.exec(text)) !== null) {
        const [fullMatch, id] = match
        const startIndex = match.index!

        // Add text before footnote
        if (startIndex > lastIndex) {
          replacements.push({
            type: 'text',
            value: text.slice(lastIndex, startIndex)
          })
        }

        // Check if there's another footnote immediately following this one
        const nextIndex = startIndex + fullMatch.length
        const remainingText = text.slice(nextIndex)
        const hasConsecutiveFootnote = /^\[\^[^\]]+\]/.test(remainingText)

        // Add footnote reference as HTML with placeholder link
        const footnoteHtml = `<sup><a href="#footnote-${footnoteFragment(id)}" class="footnote-ref">${escapeHtml(id)}</a></sup>`

        // Add spacing if there's a consecutive footnote
        const htmlWithSpacing = hasConsecutiveFootnote
          ? footnoteHtml + '&nbsp;'
          : footnoteHtml

        replacements.push({
          type: 'html',
          value: htmlWithSpacing
        })

        lastIndex = startIndex + fullMatch.length
      }

      // Add remaining text
      if (lastIndex < text.length) {
        replacements.push({
          type: 'text',
          value: text.slice(lastIndex)
        })
      }

      // Replace the text node if we found footnotes. A node that is only a
      // footnote reference (e.g. right after bold text) has one replacement.
      if (lastIndex > 0) {
        parent.children.splice(index, 1, ...replacements)
      }
    })
  }
}
