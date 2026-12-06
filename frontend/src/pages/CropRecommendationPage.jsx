// Crop Recommendation page.
// Flow: validate form -> POST /api/crop-recommendation (real Random Forest model) -> show result.
import { useState } from 'react'
import { recommendCrop } from '../api.js'
import { NumberField } from '../components/FormFields.jsx'
import { BackendNotice, ErrorPanel, PageHeader, ResultPlaceholder, SubmitButton } from '../components/Feedback.jsx'
import { AlertIcon, SproutIcon } from '../components/Icons.jsx'
import { usePrediction } from '../utils/usePrediction.js'
import { toNumbers, validateNumericFields } from '../utils/validation.js'
import { capitalize, formatNumber } from '../utils/format.js'

// Field definitions. "rule" limits = backend/schemas.py (CropRecommendationRequest).
// "Dataset range" in the help text = min/max of data/processed/crop_recommendation_clean.csv.
const FIELDS = [
  { name: 'N', label: 'Nitrogen (N)', unit: 'kg/ha', placeholder: 'e.g. 90',
    help: 'Nitrogen content ratio of the soil. Dataset range 0–140.', rule: { label: 'Nitrogen', min: 0, max: 500 } },
  { name: 'P', label: 'Phosphorus (P)', unit: 'kg/ha', placeholder: 'e.g. 42',
    help: 'Phosphorus content ratio of the soil. Dataset range 5–145.', rule: { label: 'Phosphorus', min: 0, max: 500 } },
  { name: 'K', label: 'Potassium (K)', unit: 'kg/ha', placeholder: 'e.g. 43',
    help: 'Potassium content ratio of the soil. Dataset range 5–205.', rule: { label: 'Potassium', min: 0, max: 500 } },
  { name: 'temperature', label: 'Temperature', unit: '°C', placeholder: 'e.g. 20.9',
    help: 'Average air temperature. Dataset range 8.8–43.7 °C.', rule: { label: 'Temperature', min: -20, max: 60 } },
  { name: 'humidity', label: 'Humidity', unit: '%', placeholder: 'e.g. 82',
    help: 'Relative humidity, 0–100 %. Dataset range 14.3–100 %.', rule: { label: 'Humidity', min: 0, max: 100 } },
  { name: 'ph', label: 'Soil pH', unit: 'pH', placeholder: 'e.g. 6.5',
    help: 'Soil acidity on the 0–14 scale. Dataset range 3.5–9.9.', rule: { label: 'Soil pH', min: 0, max: 14 } },
  { name: 'rainfall', label: 'Rainfall', unit: 'mm', placeholder: 'e.g. 202.9',
    help: 'Rainfall on the dataset scale. Dataset range 20.2–298.6 mm.', rule: { label: 'Rainfall', min: 0, max: 5000 } },
]

const EMPTY_FORM = { N: '', P: '', K: '', temperature: '', humidity: '', ph: '', rainfall: '' }

// Inputs of the first "rice" row of data/raw/crop_recommendation.csv (rounded), for a quick demo.
const SAMPLE_INPUT = { N: '90', P: '42', K: '43', temperature: '20.9', humidity: '82', ph: '6.5', rainfall: '202.9' }

export default function CropRecommendationPage({ health }) {
  const [values, setValues] = useState(EMPTY_FORM)
  const [errors, setErrors] = useState({})
  const [submittedInput, setSubmittedInput] = useState(null)
  const prediction = usePrediction(recommendCrop)

  function handleChange(name, value) {
    setValues((previous) => ({ ...previous, [name]: value }))
    setErrors((previous) => ({ ...previous, [name]: '' })) // clear the error while typing
  }

  function handleSubmit(event) {
    event.preventDefault()
    // 1. Validate in the browser first.
    const formErrors = validateNumericFields(values, FIELDS)
    setErrors(formErrors)
    if (Object.keys(formErrors).length > 0) return

    // 2. Send the real input to the backend.
    const input = toNumbers(values, FIELDS.map((field) => field.name))
    setSubmittedInput(input)
    prediction.run(input)
  }

  function handleReset() {
    setValues(EMPTY_FORM)
    setErrors({})
    setSubmittedInput(null)
    prediction.reset()
  }

  return (
    <div className="container page">
      <PageHeader eyebrow="Machine learning · Random Forest Classifier" title="Crop Recommendation">
        Enter the soil and climate conditions of your field. The trained model compares them with
        2,200 records of 22 crops and suggests the crop whose conditions are most similar.
      </PageHeader>

      <BackendNotice health={health} />

      <div className="tool-layout">
        <form className="card form-card" onSubmit={handleSubmit} noValidate>
          <div className="form-card__header">
            <h2>Field conditions</h2>
            <button type="button" className="button button--text" onClick={() => { setValues(SAMPLE_INPUT); setErrors({}) }}>
              Use sample values
            </button>
          </div>
          <div className="form-grid">
            {FIELDS.map((field) => (
              <NumberField key={field.name} {...field} value={values[field.name]} error={errors[field.name]} onChange={handleChange} />
            ))}
          </div>
          <div className="form-actions">
            <SubmitButton isLoading={prediction.isLoading} label="Recommend Suitable Crop" loadingLabel="Analysing conditions…" />
            <button type="button" className="button button--ghost" onClick={handleReset} disabled={prediction.isLoading}>
              Reset
            </button>
          </div>
        </form>

        <section ref={prediction.resultRef} className="result-column" aria-live="polite" aria-label="Recommendation result">
          {prediction.status === 'idle' && (
            <ResultPlaceholder title="Your recommendation will appear here"
              text="Fill in all seven fields and select “Recommend Suitable Crop”." />
          )}
          {prediction.status === 'loading' && (
            <div className="card result-loading"><span className="spinner spinner--large" aria-hidden="true" />Asking the Random Forest model…</div>
          )}
          {prediction.status === 'error' && <ErrorPanel error={prediction.error} />}
          {prediction.status === 'success' && (
            <CropRecommendationResult result={prediction.result} input={submittedInput} onReset={handleReset} />
          )}
        </section>
      </div>
    </div>
  )
}

// Displays the real backend response:
// { recommended_crop, model_confidence, message, out_of_training_range, model_used }
function CropRecommendationResult({ result, input, onReset }) {
  const confidencePercent = Math.round(result.model_confidence * 1000) / 10
  return (
    <article className="card result-card">
      <p className="eyebrow">Recommended crop</p>
      <div className="result-card__headline">
        <span className="result-card__icon"><SproutIcon /></span>
        <h2 className="result-card__crop">{capitalize(result.recommended_crop)}</h2>
      </div>
      <p className="result-card__message">{result.message}</p>

      <div className="confidence">
        <div className="confidence__label">
          <span>Model confidence</span>
          <strong>{confidencePercent}%</strong>
        </div>
        <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={confidencePercent}
          aria-label="Model confidence">
          <span style={{ width: `${confidencePercent}%` }} />
        </div>
        <p className="field__help">
          Share of the forest’s 100 decision trees’ probability given to this crop. It describes the
          model’s certainty, not a guarantee of suitability.
        </p>
      </div>

      {result.out_of_training_range?.length > 0 && (
        <div className="notice notice--warning">
          <AlertIcon className="notice__icon" />
          <div>
            <p className="notice__title">Some inputs are outside the training data range</p>
            <ul className="notice__details">
              {result.out_of_training_range.map((item) => <li key={item}>{item}</li>)}
            </ul>
          </div>
        </div>
      )}

      <h3 className="result-card__subheading">Input summary</h3>
      <dl className="summary-grid">
        {FIELDS.map((field) => (
          <div key={field.name}>
            <dt>{field.label}</dt>
            <dd>{formatNumber(input[field.name])} {field.unit}</dd>
          </div>
        ))}
      </dl>

      <p className="result-card__source">
        Generated by the trained <strong>{result.model_used}</strong> (Phase 3) from the values above.
      </p>
      <p className="disclaimer">
        This recommendation is based on patterns in the public crop recommendation dataset and should be
        treated as decision-support information. Local soil tests and expert advice should guide final decisions.
      </p>
      <button type="button" className="button button--secondary" onClick={onReset}>Try another prediction</button>
    </article>
  )
}
