// ---------------------------------------------------------------------------
// Client-side form validation.
// The limits below are COPIED from the backend's Pydantic schemas
// (backend/schemas.py) so the user gets instant feedback. The backend still
// validates everything again; this is only a convenience, not a replacement.
// ---------------------------------------------------------------------------

/**
 * Checks one numeric text field. Returns an error message, or '' if valid.
 * rule = { label, min, max, minExclusive, required }
 */
export function validateNumber(rawValue, rule) {
  const value = String(rawValue ?? '').trim()
  if (value === '') {
    return rule.required === false ? '' : `${rule.label} is required.`
  }
  const number = Number(value)
  if (!Number.isFinite(number)) {
    return `${rule.label} must be a number.`
  }
  if (rule.minExclusive !== undefined && number <= rule.minExclusive) {
    return `${rule.label} must be greater than ${rule.minExclusive}.`
  }
  if (rule.min !== undefined && number < rule.min) {
    return `${rule.label} must be at least ${rule.min}.`
  }
  if (rule.max !== undefined && number > rule.max) {
    return `${rule.label} must be at most ${rule.max}.`
  }
  return ''
}

/** Checks that a dropdown value is one of the allowed options. */
export function validateChoice(value, label, options) {
  if (!value) return `Please select a ${label.toLowerCase()}.`
  if (!options.includes(value)) return `${label} "${value}" is not supported by the model.`
  return ''
}

/**
 * Validates every numeric field of a form.
 * fields = [{ name, rule }, ...]; returns { fieldName: 'message', ... } (only invalid fields).
 */
export function validateNumericFields(values, fields) {
  const errors = {}
  for (const field of fields) {
    const message = validateNumber(values[field.name], field.rule)
    if (message) errors[field.name] = message
  }
  return errors
}

/** Converts the text values of the given fields into numbers for the API request. */
export function toNumbers(values, fieldNames) {
  const result = {}
  for (const name of fieldNames) result[name] = Number(values[name])
  return result
}
