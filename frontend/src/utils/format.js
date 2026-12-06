// Small display helpers.

/** "kidneybeans" -> "Kidneybeans", "rice" -> "Rice" */
export function capitalize(text) {
  if (!text) return ''
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** Formats a number with thousands separators and up to `digits` decimals. */
export function formatNumber(value, digits = 2) {
  return Number(value).toLocaleString('en-IN', { maximumFractionDigits: digits })
}

/** Splits a paragraph into its first sentence and the rest. */
export function splitFirstSentence(text) {
  const match = text.match(/^(.+?[.!?])\s+(.*)$/s)
  return match ? [match[1], match[2]] : [text, '']
}
