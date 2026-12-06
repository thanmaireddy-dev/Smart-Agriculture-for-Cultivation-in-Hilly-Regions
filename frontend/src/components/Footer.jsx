// Page footer with the full project title and quick links.
import { API_BASE_URL } from '../config.js'

export default function Footer({ routes }) {
  return (
    <footer className="footer">
      <div className="container footer__inner">
        <div>
          <p className="footer__brand">TerraWise</p>
          <p className="footer__tagline">Intelligent Agriculture. Informed Decisions.</p>
          <p className="footer__title">
            Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
          </p>
          <p className="footer__note">
            B.Tech Computer Science major project. Predictions come from models trained on public
            datasets and are decision-support information, not guarantees.
          </p>
        </div>
        <nav aria-label="Footer">
          <ul className="footer__links">
            {routes.map((route) => (
              <li key={route.path}><a href={`#${route.path}`}>{route.label}</a></li>
            ))}
            <li><a href={`${API_BASE_URL}/docs`} target="_blank" rel="noreferrer">API documentation</a></li>
          </ul>
        </nav>
      </div>
    </footer>
  )
}
