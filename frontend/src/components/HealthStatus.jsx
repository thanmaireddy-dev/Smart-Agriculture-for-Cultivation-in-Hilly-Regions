// Small backend connection indicator. The state comes from a real GET /health call
// made in App.jsx. Status is shown with text AND a coloured dot (not colour alone).
// Short labels are used on narrow screens.
const SHORT_LABELS = {
  checking: 'Checking…',
  connected: 'Connected',
  'model-unavailable': 'Model issue',
  disconnected: 'Offline',
}

const LABELS = {
  checking: 'Checking backend…',
  connected: 'Backend connected',
  'model-unavailable': 'Model unavailable',
  disconnected: 'Backend disconnected',
}

export default function HealthStatus({ health }) {
  return (
    <span className={`health health--${health.state}`} role="status" title={health.detail}>
      <span className="health__dot" aria-hidden="true" />
      <span className="health__label">{LABELS[health.state]}</span>
      <span className="health__label--short" aria-hidden="true">{SHORT_LABELS[health.state]}</span>
    </span>
  )
}
