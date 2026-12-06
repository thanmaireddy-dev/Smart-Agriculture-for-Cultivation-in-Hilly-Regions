// Irrigation Guidance page.
// Flow: validate form -> POST /api/irrigation-guidance (backend rule engine) -> show advice.
// The frontend does NOT decide anything itself: advice, level and rules all come from the backend.
import { useState } from 'react'
import { getIrrigationGuidance } from '../api.js'
import categories from '../data/categories.json'
import { NumberField, SelectField } from '../components/FormFields.jsx'
import { BackendNotice, ErrorPanel, PageHeader, ResultPlaceholder, SubmitButton } from '../components/Feedback.jsx'
import { ArrowDownIcon, ArrowUpIcon, EqualIcon, InfoIcon } from '../components/Icons.jsx'
import { usePrediction } from '../utils/usePrediction.js'
import { toNumbers, validateNumericFields } from '../utils/validation.js'
import { capitalize, formatNumber, splitFirstSentence } from '../utils/format.js'

// "rule" limits = backend/schemas.py (IrrigationGuidanceRequest).
const FIELDS = [
  { name: 'rainfall', label: 'Rainfall', unit: 'mm', placeholder: 'e.g. 45',
    help: 'Same scale as the crop recommendation dataset. Below 65 mm counts as low, 125 mm or more as high.',
    rule: { label: 'Rainfall', min: 0, max: 5000 } },
  { name: 'temperature', label: 'Temperature', unit: '°C', placeholder: 'e.g. 31',
    help: '29 °C or more counts as high (top quarter of the dataset).', rule: { label: 'Temperature', min: -20, max: 60 } },
  { name: 'humidity', label: 'Humidity', unit: '%', placeholder: 'e.g. 50',
    help: 'Relative humidity, 0–100 %. Below 60 % counts as low.', rule: { label: 'Humidity', min: 0, max: 100 } },
]

const CROP_OPTIONS = categories.recommendationCrops.map((crop) => ({ value: crop, label: capitalize(crop) }))
const EMPTY_FORM = { rainfall: '', temperature: '', humidity: '', crop: '' }
const SAMPLE_INPUT = { rainfall: '45', temperature: '31', humidity: '50', crop: 'maize' }

// Visual indicator for the backend's water_demand_level ('Lower' | 'Normal' | 'Higher').
// Icon + text, so the level is never communicated by colour alone.
const LEVEL_STYLE = {
  Lower: { Icon: ArrowDownIcon, className: 'level--lower', text: 'Lower water demand' },
  Normal: { Icon: EqualIcon, className: 'level--normal', text: 'Normal water demand' },
  Higher: { Icon: ArrowUpIcon, className: 'level--higher', text: 'Higher water demand' },
}

export default function IrrigationPage({ health }) {
  const [values, setValues] = useState(EMPTY_FORM)
  const [errors, setErrors] = useState({})
  const [submittedInput, setSubmittedInput] = useState(null)
  const guidance = usePrediction(getIrrigationGuidance)

  function handleChange(name, value) {
    setValues((previous) => ({ ...previous, [name]: value }))
    setErrors((previous) => ({ ...previous, [name]: '' }))
  }

  function handleSubmit(event) {
    event.preventDefault()
    const formErrors = validateNumericFields(values, FIELDS)
    if (values.crop && !categories.recommendationCrops.includes(values.crop)) {
      formErrors.crop = 'This crop is not supported for irrigation guidance.'
    }
    setErrors(formErrors)
    if (Object.keys(formErrors).length > 0) return

    const input = toNumbers(values, FIELDS.map((field) => field.name))
    if (values.crop) input.crop = values.crop // optional field: only sent when chosen
    setSubmittedInput(input)
    guidance.run(input)
  }

  function handleReset() {
    setValues(EMPTY_FORM)
    setErrors({})
    setSubmittedInput(null)
    guidance.reset()
  }

  return (
    <div className="container page">
      <PageHeader eyebrow="Rule-based decision support · not a trained model" title="Irrigation Guidance">
        Get indicative advice on whether irrigation may be needed, based on rainfall, temperature and
        humidity. The thresholds come from the quartiles of the crop recommendation dataset.
      </PageHeader>

      <BackendNotice health={health} />

      <div className="tool-layout">
        <form className="card form-card" onSubmit={handleSubmit} noValidate>
          <div className="form-card__header">
            <h2>Current conditions</h2>
            <button type="button" className="button button--text" onClick={() => { setValues(SAMPLE_INPUT); setErrors({}) }}>
              Use sample values
            </button>
          </div>
          <div className="form-grid">
            {FIELDS.map((field) => (
              <NumberField key={field.name} {...field} value={values[field.name]} error={errors[field.name]} onChange={handleChange} />
            ))}
            <SelectField name="crop" label="Crop (optional)" placeholder="No specific crop" options={CROP_OPTIONS}
              required={false}
              help="Optional: compares rainfall with this crop’s average in the dataset."
              value={values.crop} error={errors.crop} onChange={handleChange} />
          </div>
          <div className="notice notice--info">
            <InfoIcon className="notice__icon" />
            <p>
              Our data has no soil-moisture, evapotranspiration, slope or crop growth-stage measurements, so
              this is indicative guidance, not a precise irrigation schedule or water quantity.
            </p>
          </div>
          <div className="form-actions">
            <SubmitButton isLoading={guidance.isLoading} label="Get Irrigation Guidance" loadingLabel="Applying rules…" />
            <button type="button" className="button button--ghost" onClick={handleReset} disabled={guidance.isLoading}>
              Reset
            </button>
          </div>
        </form>

        <section ref={guidance.resultRef} className="result-column" aria-live="polite" aria-label="Irrigation guidance result">
          {guidance.status === 'idle' && (
            <ResultPlaceholder title="Your irrigation advisory will appear here"
              text="Enter rainfall, temperature and humidity and select “Get Irrigation Guidance”." />
          )}
          {guidance.status === 'loading' && (
            <div className="card result-loading"><span className="spinner spinner--large" aria-hidden="true" />Applying the guidance rules…</div>
          )}
          {guidance.status === 'error' && <ErrorPanel error={guidance.error} />}
          {guidance.status === 'success' && (
            <IrrigationResult result={guidance.result} input={submittedInput} onReset={handleReset} />
          )}
        </section>
      </div>
    </div>
  )
}

// Displays the real backend response:
// { irrigation_advice, water_demand_level, rules_applied, factors_considered, note }
function IrrigationResult({ result, input, onReset }) {
  const level = LEVEL_STYLE[result.water_demand_level] || LEVEL_STYLE.Normal
  const [headline, rest] = splitFirstSentence(result.irrigation_advice)
  return (
    <article className="card result-card">
      <p className="eyebrow">Irrigation advisory</p>
      <p className={`level ${level.className}`}>
        <level.Icon /> {level.text}
        <span className="visually-hidden"> (backend level: {result.water_demand_level})</span>
      </p>
      <h2 className="result-card__advice">{headline}</h2>
      {rest && <p className="result-card__message">{rest}</p>}

      <h3 className="result-card__subheading">Rules applied</h3>
      <ul className="rule-list">
        {result.rules_applied.map((rule) => <li key={rule}>{rule}</li>)}
      </ul>

      <h3 className="result-card__subheading">Factors considered</h3>
      <ul className="chip-list">
        {result.factors_considered.map((factor) => <li key={factor} className="chip">{factor}</li>)}
      </ul>

      <h3 className="result-card__subheading">Input summary</h3>
      <dl className="summary-grid">
        <div><dt>Rainfall</dt><dd>{formatNumber(input.rainfall)} mm</dd></div>
        <div><dt>Temperature</dt><dd>{formatNumber(input.temperature)} °C</dd></div>
        <div><dt>Humidity</dt><dd>{formatNumber(input.humidity)} %</dd></div>
        <div><dt>Crop</dt><dd>{input.crop ? capitalize(input.crop) : 'Not specified'}</dd></div>
      </dl>

      <p className="disclaimer"><strong>Limitation:</strong> {result.note}</p>
      <button type="button" className="button button--secondary" onClick={onReset}>Try other conditions</button>
    </article>
  )
}
