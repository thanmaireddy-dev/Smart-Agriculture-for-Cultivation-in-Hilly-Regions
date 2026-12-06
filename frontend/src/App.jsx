// ---------------------------------------------------------------------------
// App.jsx: the application shell.
//  1. Simple hash-based navigation (#/crop-recommendation etc.), so no router
//     library and no server configuration are needed.
//  2. Checks the backend with GET /health on start and every 20 seconds.
//  3. Renders the navbar, the current page and the footer.
// ---------------------------------------------------------------------------
import { useEffect, useState } from 'react'
import { getHealth } from './api.js'
import { HEALTH_CHECK_INTERVAL_MS } from './config.js'
import Navbar from './components/Navbar.jsx'
import Footer from './components/Footer.jsx'
import HomePage from './pages/HomePage.jsx'
import CropRecommendationPage from './pages/CropRecommendationPage.jsx'
import YieldPredictionPage from './pages/YieldPredictionPage.jsx'
import IrrigationPage from './pages/IrrigationPage.jsx'
import ModelInsightsPage from './pages/ModelInsightsPage.jsx'
import AboutPage from './pages/AboutPage.jsx'

// Every page of the application. The navbar and footer are built from this list.
const ROUTES = [
  { path: '/', label: 'Home', title: 'Home', Page: HomePage },
  { path: '/crop-recommendation', label: 'Crop Recommendation', title: 'Crop Recommendation', Page: CropRecommendationPage },
  { path: '/yield-prediction', label: 'Yield Prediction', title: 'Yield Prediction', Page: YieldPredictionPage },
  { path: '/irrigation-guidance', label: 'Irrigation Guidance', title: 'Irrigation Guidance', Page: IrrigationPage },
  { path: '/model-insights', label: 'Model Insights', title: 'Model Insights', Page: ModelInsightsPage },
  { path: '/about', label: 'About', title: 'About the Project', Page: AboutPage },
]

// "#/yield-prediction" -> "/yield-prediction"; unknown paths fall back to Home.
function readPathFromHash() {
  const path = window.location.hash.replace(/^#/, '') || '/'
  return ROUTES.some((route) => route.path === path) ? path : '/'
}

// Turns the /health response into one of four states for the status indicator.
function interpretHealth(body) {
  const missing = Object.entries(body.models_loaded || {})
    .filter(([, loaded]) => !loaded)
    .map(([name]) => name)
  if (body.status === 'healthy' && missing.length === 0) {
    return { state: 'connected', detail: `All models loaded. Yield model: ${body.selected_yield_model}.` }
  }
  return {
    state: 'model-unavailable',
    detail: `Not loaded: ${missing.join(', ') || 'unknown'}. Check the backend console and the models/ folder.`,
  }
}

export default function App() {
  const [currentPath, setCurrentPath] = useState(readPathFromHash)
  const [health, setHealth] = useState({ state: 'checking', detail: 'Contacting the backend…' })

  // Navigation: update the page when the URL hash changes, and scroll to the top.
  useEffect(() => {
    function handleHashChange() {
      setCurrentPath(readPathFromHash())
      window.scrollTo({ top: 0 })
    }
    window.addEventListener('hashchange', handleHashChange)
    return () => window.removeEventListener('hashchange', handleHashChange)
  }, [])

  // Backend health check (real GET /health request, repeated on an interval).
  useEffect(() => {
    let cancelled = false
    async function checkHealth() {
      try {
        const body = await getHealth()
        if (!cancelled) setHealth(interpretHealth(body))
      } catch (error) {
        if (!cancelled) setHealth({ state: 'disconnected', detail: error.message })
      }
    }
    checkHealth()
    const timer = setInterval(checkHealth, HEALTH_CHECK_INTERVAL_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [])

  const route = ROUTES.find((item) => item.path === currentPath)
  const { Page } = route

  // Keep the browser tab title in sync with the page.
  useEffect(() => {
    document.title = `${route.title} · TerraWise`
  }, [route])

  return (
    <>
      <a href="#main-content" className="skip-link" onClick={(event) => {
        event.preventDefault()
        document.getElementById('main-content')?.focus()
      }}>Skip to content</a>
      <Navbar routes={ROUTES} currentPath={currentPath} health={health} />
      <main id="main-content" tabIndex={-1}>
        <Page health={health} />
      </main>
      <Footer routes={ROUTES} />
    </>
  )
}
