// ---------------------------------------------------------------------------
// The ONE place where the backend address is configured.
// Set VITE_API_BASE_URL in frontend/.env (see .env.example). If it is not set,
// the local development address of the FastAPI backend is used.
// ---------------------------------------------------------------------------
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

// Command shown to the user when the backend cannot be reached.
export const BACKEND_START_COMMAND =
  'python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload'

// How long we wait for the backend before giving up (milliseconds).
export const REQUEST_TIMEOUT_MS = 30000

// How often the navbar re-checks GET /health (milliseconds).
export const HEALTH_CHECK_INTERVAL_MS = 20000
