// Reusable labelled form controls. Each control is connected to its label,
// help text and error message (htmlFor / aria-describedby) for accessibility.

export function NumberField({ name, label, unit, help, placeholder, value, error, onChange, step = 'any' }) {
  const helpId = `${name}-help`
  const errorId = `${name}-error`
  return (
    <div className={`field ${error ? 'field--error' : ''}`}>
      <label htmlFor={name} className="field__label">
        {label} {unit && <span className="field__unit">({unit})</span>}
      </label>
      <input
        id={name}
        name={name}
        type="number"
        inputMode="decimal"
        step={step}
        placeholder={placeholder}
        value={value}
        onChange={(event) => onChange(name, event.target.value)}
        aria-invalid={Boolean(error)}
        aria-describedby={`${helpId}${error ? ` ${errorId}` : ''}`}
        required
      />
      <p id={helpId} className="field__help">{help}</p>
      {error && <p id={errorId} className="field__error" role="alert">{error}</p>}
    </div>
  )
}

export function SelectField({ name, label, help, value, error, onChange, options, groups, placeholder, required = true }) {
  const helpId = `${name}-help`
  const errorId = `${name}-error`
  return (
    <div className={`field ${error ? 'field--error' : ''}`}>
      <label htmlFor={name} className="field__label">{label}</label>
      <select
        id={name}
        name={name}
        value={value}
        onChange={(event) => onChange(name, event.target.value)}
        aria-invalid={Boolean(error)}
        aria-describedby={`${helpId}${error ? ` ${errorId}` : ''}`}
        required={required}
      >
        <option value="">{placeholder}</option>
        {/* Either grouped options (e.g. hilly / other states) or a flat list */}
        {groups
          ? groups.map((group) => (
              <optgroup key={group.label} label={group.label}>
                {group.options.map((option) => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </optgroup>
            ))
          : options.map((option) => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
      </select>
      <p id={helpId} className="field__help">{help}</p>
      {error && <p id={errorId} className="field__error" role="alert">{error}</p>}
    </div>
  )
}
