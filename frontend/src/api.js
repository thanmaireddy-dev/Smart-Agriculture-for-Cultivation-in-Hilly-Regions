// ---------------------------------------------------------------------------
// api.js: ALL communication with the FastAPI backend happens in this file.
//
// Every function sends the user's real input to a real endpoint and returns the
// real JSON response. Nothing here invents or caches predictions.
//
// Backend error format (Phase 4, backend/main.py):
//   { "success": false, "error": "Input validation failed.", "details": ["ph: ..."] }
// Status codes: 400 unsupported category, 422 invalid input,
//               503 model not loaded, 500 internal error.
// ---------------------------------------------------------------------------
import { API_BASE_URL, BACKEND_START_COMMAND, REQUEST_TIMEOUT_MS } from './config.js'

// A readable error that the pages can show directly to the user.
export class ApiError extends Error {
  constructor(kind, message, details = []) {
    super(message)
    this.kind = kind // 'offline' | 'validation' | 'unsupported' | 'model' | 'server' | 'empty' | 'timeout'
    this.details = details
  }
}

// Long backend detail lines (e.g. the list of all 53 supported crops) are shortened for display.
function shortenDetail(text) {
  return text.length > 220 ? text.slice(0, 220) + '…' : text
}

/**
 * Sends one request to the backend and returns the parsed JSON body.
 * Converts every kind of failure into an ApiError with a friendly message,
 * so no Python stack trace or raw browser error ever reaches the screen.
 */
async function request(path, options = {}) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS)

  let response
  try {
    response = await fetch(API_BASE_URL + path, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      signal: controller.signal,
    })
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new ApiError('timeout', 'The backend took too long to respond. Please try again.')
    }
    // fetch() only throws here when the server cannot be reached at all.
    throw new ApiError(
      'offline',
      `Cannot reach the backend at ${API_BASE_URL}. Start it from the project folder with: ${BACKEND_START_COMMAND}`,
    )
  } finally {
    clearTimeout(timer)
  }

  // Read the body as text first so an empty or non-JSON body is handled cleanly.
  const text = await response.text()
  let body = null
  if (text) {
    try {
      body = JSON.parse(text)
    } catch {
      body = null
    }
  }

  if (!response.ok) {
    const details = Array.isArray(body?.details) ? body.details.map(shortenDetail) : []
    switch (response.status) {
      case 400:
        throw new ApiError('unsupported', body?.error || 'One of the selected values is not supported by the model.', details)
      case 422:
        throw new ApiError('validation', 'The backend rejected some inputs. Please correct them and try again.', details)
      case 503:
        throw new ApiError('model', 'The required model is not loaded on the backend. Check the backend console and the models/ folder.')
      default:
        throw new ApiError('server', `The backend reported an error (HTTP ${response.status}). Please try again.`)
    }
  }

  if (!body || typeof body !== 'object') {
    throw new ApiError('empty', 'The backend returned an empty or unreadable response.')
  }
  return body
}

// GET /health -> { status, models_loaded, selected_yield_model }
export function getHealth() {
  return request('/health', { method: 'GET' })
}

// POST /api/crop-recommendation
// input: { N, P, K, temperature, humidity, ph, rainfall } (numbers)
export function recommendCrop(input) {
  return request('/api/crop-recommendation', { method: 'POST', body: JSON.stringify(input) })
}

// POST /api/yield-prediction
// input: { crop, state, season, area, annual_rainfall, fertilizer, pesticide }
export function predictYield(input) {
  return request('/api/yield-prediction', { method: 'POST', body: JSON.stringify(input) })
}

// POST /api/irrigation-guidance
// input: { rainfall, temperature, humidity, crop? }
export function getIrrigationGuidance(input) {
  return request('/api/irrigation-guidance', { method: 'POST', body: JSON.stringify(input) })
}
