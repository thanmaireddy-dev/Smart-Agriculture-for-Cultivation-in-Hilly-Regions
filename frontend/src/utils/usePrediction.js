// ---------------------------------------------------------------------------
// usePrediction: a small React hook shared by the three prediction pages.
// It keeps track of the request state so every form behaves the same way:
//   'idle' -> 'loading' -> 'success' (result) or 'error' (error message)
// While loading, run() ignores new calls, which prevents double submissions.
// ---------------------------------------------------------------------------
import { useEffect, useRef, useState } from 'react'

export function usePrediction(apiFunction) {
  const [status, setStatus] = useState('idle')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const busy = useRef(false) // true while a request is running
  const resultRef = useRef(null) // attach to the result area of the page

  // On small screens the result appears below the form: scroll it into view when ready.
  useEffect(() => {
    if ((status === 'success' || status === 'error') && resultRef.current) {
      const top = resultRef.current.getBoundingClientRect().top
      if (top > window.innerHeight * 0.6) resultRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }, [status])

  async function run(input) {
    if (busy.current) return // a request is already in progress
    busy.current = true
    setStatus('loading')
    setError(null)
    setResult(null)
    try {
      const response = await apiFunction(input) // real backend call (see api.js)
      setResult(response)
      setStatus('success')
    } catch (apiError) {
      setError(apiError)
      setStatus('error')
    } finally {
      busy.current = false
    }
  }

  function reset() {
    setStatus('idle')
    setResult(null)
    setError(null)
  }

  return { status, result, error, run, reset, resultRef, isLoading: status === 'loading' }
}
