import type { i18n as I18n } from 'i18next'

/**
 * Keep `<html lang>` on the active UI language (WCAG 3.1.1).
 *
 * The entry HTML ships a static `lang="en"`, so without this every other
 * locale is announced as English by screen readers. Locale ids use
 * underscores (`zh_TW`); the attribute takes a BCP-47 tag (`zh-TW`).
 *
 * Writes the instance's current language at once, then follows every
 * `languageChanged`. Returns the unsubscribe function.
 */
export const syncDocumentLanguage = (instance: I18n): (() => void) => {
  const apply = (language: string | undefined) => {
    if (language && typeof document !== 'undefined') {
      document.documentElement.lang = language.replace(/_/g, '-')
    }
  }
  apply(instance.language)
  instance.on('languageChanged', apply)
  return () => {
    instance.off('languageChanged', apply)
  }
}
