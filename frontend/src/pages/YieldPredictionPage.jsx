// Crop-Yield Prediction page.
// Flow: validate form -> POST /api/yield-prediction (real Random Forest Regressor) -> show result.
import { useState } from 'react'
import { predictYield } from '../api.js'
import categories from '../data/categories.json'
import { NumberField, SelectField } from '../components/FormFields.jsx'
import { BackendNotice, ErrorPanel, PageHeader, ResultPlaceholder, SubmitButton } from '../components/Feedback.jsx'
import { CheckIcon, InfoIcon, MountainIcon } from '../components/Icons.jsx'
import { usePrediction } from '../utils/usePrediction.js'
import { toNumbers, validateChoice, validateNumericFields } from '../utils/validation.js'
import { formatNumber } from '../utils/format.js'

// Dropdown options come from categories.json, which is generated from the 95 training
// columns in models/model_metadata.json, so only categories the model knows can be chosen.
const byName = (a, b) => a.localeCompare(b, 'en', { sensitivity: 'base' })
const asOptions = (list) => [...list].sort(byName).map((item) => ({ value: item, label: item }))
const CROP_OPTIONS = asOptions(categories.yieldCrops)
const SEASON_OPTIONS = asOptions(categories.yieldSeasons)
const STATE_GROUPS = [
  { label: 'Identified hilly / mountainous states', options: asOptions(categories.hillyStates) },
  { label: 'Other states', options: asOptions(categories.yieldStates.filter((s) => !categories.hillyStates.includes(s))) },
]

// Numeric fields. "rule" limits = backend/schemas.py (YieldPredictionRequest).
const NUMERIC_FIELDS = [
  { name: 'area', label: 'Cultivated Area', unit: 'hectares', placeholder: 'e.g. 21193',
    help: 'Total area under the crop. Must be greater than 0.', rule: { label: 'Cultivated area', minExclusive: 0 } },
  { name: 'annual_rainfall', label: 'Annual Rainfall', unit: 'mm', placeholder: 'e.g. 1378.9',
    help: 'Annual rainfall of the state. Dataset range 301–6,553 mm.', rule: { label: 'Annual rainfall', min: 0, max: 15000 } },
  { name: 'fertilizer', label: 'Fertilizer', unit: 'kg', placeholder: 'e.g. 3640109.68',
    help: 'TOTAL fertilizer used on the whole area (not per hectare).', rule: { label: 'Fertilizer', min: 0 } },
  { name: 'pesticide', label: 'Pesticide', unit: 'kg', placeholder: 'e.g. 7841.41',
    help: 'TOTAL pesticide used on the whole area (not per hectare).', rule: { label: 'Pesticide', min: 0 } },
]

const EMPTY_FORM = { crop: '', state: '', season: '', area: '', annual_rainfall: '', fertilizer: '', pesticide: '' }

// A real record of data/raw/crop_yield.csv (Maize, Uttarakhand, Kharif, 2019; a held-out test year).
const SAMPLE_INPUT = {
  crop: 'Maize', state: 'Uttarakhand', season: 'Kharif',
  area: '21193', annual_rainfall: '1378.9', fertilizer: '3640109.68', pesticide: '7841.41',
}

export default function YieldPredictionPage({ health }) {
  const [values, setValues] = useState(EMPTY_FORM)
  const [errors, setErrors] = useState({})
  const [submittedInput, setSubmittedInput] = useState(null)
  const prediction = usePrediction(predictYield)

  function handleChange(name, value) {
    setValues((previous) => ({ ...previous, [name]: value }))
    setErrors((previous) => ({ ...previous, [name]: '' }))
  }

  function validate() {
    const formErrors = validateNumericFields(values, NUMERIC_FIELDS)
    const cropError = validateChoice(values.crop, 'Crop', categories.yieldCrops)
    const stateError = validateChoice(values.state, 'State', categories.yieldStates)
    const seasonError = validateChoice(values.season, 'Season', categories.yieldSeasons)
    if (cropError) formErrors.crop = cropError
    if (stateError) formErrors.state = stateError
    if (seasonError) formErrors.season = seasonError
    return formErrors
  }

  function handleSubmit(event) {
    event.preventDefault()
    const formErrors = validate()
    setErrors(formErrors)
    if (Object.keys(formErrors).length > 0) return

    const input = {
      crop: values.crop,
      state: values.state,
      season: values.season,
      ...toNumbers(values, NUMERIC_FIELDS.map((field) => field.name)),
    }
    setSubmittedInput(input)
    prediction.run(input) // real backend call
  }

  function handleReset() {
    setValues(EMPTY_FORM)
    setErrors({})
    setSubmittedInput(null)
    prediction.reset()
  }

  return (
    <div className="container page">
      <PageHeader eyebrow="Machine learning · Random Forest Regressor" title="Crop-Yield Prediction">
        Estimate the yield of a crop from its state, season, cultivated area, annual rainfall and the
        total fertilizer and pesticide used. The model learned from historical Indian crop records.
      </PageHeader>

      <BackendNotice health={health} />

      <div className="tool-layout">
        <form className="card form-card" onSubmit={handleSubmit} noValidate>
          <div className="form-card__header">
            <h2>Crop and inputs</h2>
            <button type="button" className="button button--text" onClick={() => { setValues(SAMPLE_INPUT); setErrors({}) }}>
              Use sample values
            </button>
          </div>
          <div className="form-grid">
            <SelectField name="crop" label="Crop" placeholder="Select a crop" options={CROP_OPTIONS}
              help={`${CROP_OPTIONS.length} crops known to the model.`}
              value={values.crop} error={errors.crop} onChange={handleChange} />
            <SelectField name="season" label="Season" placeholder="Select a season" options={SEASON_OPTIONS}
              help="Cropping season as recorded in the dataset."
              value={values.season} error={errors.season} onChange={handleChange} />
            <div className="form-grid__full">
              <SelectField name="state" label="State" placeholder="Select a state" groups={STATE_GROUPS}
                help="The 11 identified hilly states are listed first."
                value={values.state} error={errors.state} onChange={handleChange} />
            </div>
            {NUMERIC_FIELDS.map((field) => (
              <NumberField key={field.name} {...field} value={values[field.name]} error={errors[field.name]} onChange={handleChange} />
            ))}
          </div>
          <div className="form-actions">
            <SubmitButton isLoading={prediction.isLoading} label="Predict Crop Yield" loadingLabel="Predicting yield…" />
            <button type="button" className="button button--ghost" onClick={handleReset} disabled={prediction.isLoading}>
              Reset
            </button>
          </div>
        </form>

        <section ref={prediction.resultRef} className="result-column" aria-live="polite" aria-label="Yield prediction result">
          {prediction.status === 'idle' && (
            <ResultPlaceholder title="Your yield estimate will appear here"
              text="Select a crop, season and state, enter the four quantities and select “Predict Crop Yield”." />
          )}
          {prediction.status === 'loading' && (
            <div className="card result-loading"><span className="spinner spinner--large" aria-hidden="true" />Running the yield model…</div>
          )}
          {prediction.status === 'error' && <ErrorPanel error={prediction.error} />}
          {prediction.status === 'success' && (
            <YieldPredictionResult result={prediction.result} input={submittedInput} onReset={handleReset} />
          )}
        </section>
      </div>
    </div>
  )
}

// Displays the real backend response:
// { predicted_yield, unit, model_used, crop, state, season, is_hilly_region,
//   fertilizer_per_ha, pesticide_per_ha, message }
function YieldPredictionResult({ result, input, onReset }) {
  return (
    <article className="card result-card">
      <p className="eyebrow">Predicted yield</p>
      <p className="yield-figure">
        <span className="yield-figure__value">{formatNumber(result.predicted_yield, 2)}</span>
        <span className="yield-figure__unit">{result.unit}</span>
      </p>
      <p className="result-card__meta">
        {result.crop} · {result.state} · {result.season} season
      </p>

      <div className={`badge-row`}>
        <span className="badge">
          <InfoIcon /> Model: {result.model_used}
        </span>
        {result.is_hilly_region ? (
          <span className="badge badge--accent"><MountainIcon /> Hilly region: Yes, one of the 11 identified hilly states</span>
        ) : (
          <span className="badge badge--muted"><CheckIcon /> Hilly region: No, outside the 11 identified hilly states</span>
        )}
      </div>

      <p className="result-card__message">{result.message}</p>

      <h3 className="result-card__subheading">Input summary</h3>
      <dl className="summary-grid">
        <div><dt>Cultivated area</dt><dd>{formatNumber(input.area)} ha</dd></div>
        <div><dt>Annual rainfall</dt><dd>{formatNumber(input.annual_rainfall)} mm</dd></div>
        <div><dt>Fertilizer (total)</dt><dd>{formatNumber(input.fertilizer)} kg</dd></div>
        <div><dt>Pesticide (total)</dt><dd>{formatNumber(input.pesticide)} kg</dd></div>
        <div><dt>Fertilizer per hectare</dt><dd>{formatNumber(result.fertilizer_per_ha)} kg/ha</dd></div>
        <div><dt>Pesticide per hectare</dt><dd>{formatNumber(result.pesticide_per_ha, 4)} kg/ha</dd></div>
      </dl>
      <p className="field__help">Per-hectare values are calculated by the backend (total ÷ area) and used as model inputs.</p>

      <p className="result-card__source">
        The prediction is generated using historical agricultural records and the trained Random Forest
        regression model.
      </p>
      <p className="disclaimer">
        This is an estimate, not a guaranteed harvest. The dataset has no altitude, slope or soil
        measurements; state and season act as broad regional indicators. On the held-out hilly-state
        test data the model’s average error (MAE) was 0.504 t/ha.
      </p>
      <button type="button" className="button button--secondary" onClick={onReset}>Try another prediction</button>
    </article>
  )
}
