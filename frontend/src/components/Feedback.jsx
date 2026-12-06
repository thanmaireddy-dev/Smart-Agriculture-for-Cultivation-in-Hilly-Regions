// Shared feedback elements used by all three prediction pages:
// the submit button with a loading state, the error panel, the backend-offline
// notice and the "waiting for input" placeholder.
import { BACKEND_START_COMMAND } from '../config.js'
import { AlertIcon, InfoIcon } from './Icons.jsx'

export function SubmitButton({ isLoading, label, loadingLabel }) {
  return (
    <button type="submit" className="button button--primary" disabled={isLoading} aria-busy={isLoading}>
      {isLoading && <span className="spinner" aria-hidden="true" />}
      {isLoading ? loadingLabel : label}
    </button>
  )
}

// Shows an ApiError (see api.js) as a readable message with optional details.
export function ErrorPanel({ error }) {
  if (!error) return null
  return (
    <div className="notice notice--error" role="alert">
      <AlertIcon className="notice__icon" />
      <div>
        <p className="notice__title">Request failed</p>
        <p>{error.message}</p>
        {error.details?.length > 0 && (
          <ul className="notice__details">
            {error.details.map((detail) => <li key={detail}>{detail}</li>)}
          </ul>
        )}
      </div>
    </div>
  )
}

// Shown above a form when GET /health fails, so the user knows why predictions will not work.
export function BackendNotice({ health }) {
  if (health.state === 'disconnected') {
    return (
      <div className="notice notice--warning" role="status">
        <AlertIcon className="notice__icon" />
        <div>
          <p className="notice__title">The backend is not reachable</p>
          <p>Predictions need the FastAPI backend. From the project folder, run:</p>
          <code className="command">{BACKEND_START_COMMAND}</code>
        </div>
      </div>
    )
  }
  if (health.state === 'model-unavailable') {
    return (
      <div className="notice notice--warning" role="status">
        <AlertIcon className="notice__icon" />
        <div>
          <p className="notice__title">A model is not loaded</p>
          <p>{health.detail}</p>
        </div>
      </div>
    )
  }
  return null
}

export function ResultPlaceholder({ title, text }) {
  return (
    <div className="result-placeholder">
      <InfoIcon className="result-placeholder__icon" />
      <p className="result-placeholder__title">{title}</p>
      <p>{text}</p>
    </div>
  )
}

export function PageHeader({ eyebrow, title, children }) {
  return (
    <header className="page-header">
      <p className="eyebrow">{eyebrow}</p>
      <h1>{title}</h1>
      <p className="page-header__lead">{children}</p>
    </header>
  )
}
