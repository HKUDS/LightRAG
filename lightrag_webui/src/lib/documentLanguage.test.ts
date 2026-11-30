import { afterEach, expect, test } from 'bun:test'
import { createInstance } from 'i18next'

import { syncDocumentLanguage } from '@/lib/documentLanguage'

afterEach(() => {
  // The DOM is process-wide: leave the shell's default behind.
  document.documentElement.lang = 'en'
})

test('lang follows the active language as a BCP-47 tag until unsubscribed', async () => {
  // A private instance, so the shared test i18n keeps its language.
  const instance = createInstance()
  await instance.init({ lng: 'de', resources: {} })

  const unsubscribe = syncDocumentLanguage(instance)
  // Initial sync covers a non-English start.
  expect(document.documentElement.lang).toBe('de')

  // zh_TW is the one locale id that is not already a valid BCP-47 tag.
  await instance.changeLanguage('zh_TW')
  expect(document.documentElement.lang).toBe('zh-TW')

  unsubscribe()
  await instance.changeLanguage('ja')
  // A leaked listener would have written 'ja' here.
  expect(document.documentElement.lang).toBe('zh-TW')
})
