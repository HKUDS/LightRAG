// Shared by the visible property label, the edit button's accessible name and
// PropertyEditDialog's title, so a screen reader announces the same translated
// name the user sees. Unknown names fall back to the raw key.
export const getPropertyNameTranslation = (t: (key: string) => string, propName: string): string => {
  const translationKey = `graphPanel.propertiesView.node.propertyNames.${propName}`
  const translation = t(translationKey)
  return translation === translationKey ? propName : translation
}
