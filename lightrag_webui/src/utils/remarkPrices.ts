import type { Plugin } from 'unified'
import type { Root } from 'mdast'
import type { Code, State } from 'micromark-util-types'
// Declares `micromarkExtensions` on the processor's data.
import type {} from 'remark-parse'

const DOLLAR = 36

/**
 * A single-dollar span, with the character on either side, that is two prices
 * (or a price and the start of a formula) and not a formula. It starts with a
 * digit, and its second dollar is an opening one: a digit follows it
 * ("$5 to $8"), or it has a space or "(" before it and none after it
 * ("$5 each for $n$ units"). "US$ 5" and "R$ 5" are prices by their letter.
 */
const PRICES = /^[^]\$\d[^]*(?:\$\d|[\s(]\$\S)$|^[A-Za-z]\$\s\d/

/**
 * Keep prices as text. Must come after remark-math, whose "$" tokenizer it
 * wraps: a rejected span is read again as ordinary Markdown, so bold text or
 * a real formula inside it still works.
 */
export const remarkPrices: Plugin<[], Root> = function () {
  for (const { text } of this.data().micromarkExtensions ?? []) {
    const math = text?.[DOLLAR]
    if (!math || Array.isArray(math)) continue

    text[DOLLAR] = {
      ...math,
      tokenize(effects, ok, nok) {
        const char = (code: Code) => (code === null || code < 0 ? ' ' : String.fromCharCode(code))
        const before = char(this.previous)
        const end: State = (after) => {
          const [, token] = this.events[this.events.length - 1]
          const span = before + this.sliceSerialize(token) + char(after)
          return PRICES.test(span) ? nok(after) : ok(after)
        }
        return math.tokenize.call(this, effects, end, nok)
      }
    }
  }
}
