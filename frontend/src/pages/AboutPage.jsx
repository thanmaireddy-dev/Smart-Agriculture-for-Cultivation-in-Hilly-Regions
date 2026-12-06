// About page: project title, objective, methodology, technologies and scope.
import { API_BASE_URL } from '../config.js'

const METHODOLOGY = [
  'Public agricultural dataset collection',
  'Data cleaning and preprocessing',
  'Exploratory data analysis',
  'Random Forest crop recommendation',
  'Random Forest and XGBoost yield prediction',
  'Basic rule-based irrigation guidance',
  'FastAPI backend integration',
  'Web-based dashboard',
]

// Only technologies that are actually used in this repository.
const TECHNOLOGIES = [
  { group: 'Data & machine learning', items: ['Python', 'Pandas', 'NumPy', 'Scikit-learn', 'XGBoost', 'Joblib', 'Matplotlib', 'Seaborn', 'Jupyter'] },
  { group: 'Backend', items: ['FastAPI', 'Pydantic', 'Uvicorn', 'Pytest'] },
  { group: 'Frontend', items: ['React', 'Vite', 'HTML', 'CSS', 'JavaScript'] },
]

const SCOPE_NOTES = [
  'The current implementation uses public datasets (a crop recommendation dataset and an Indian state-level crop-yield dataset).',
  'Physical IoT sensors are not used; all inputs are entered by the user.',
  'The system is a decision-support tool. It informs decisions but does not replace soil testing or expert advice.',
  'Predictions depend on the available historical data (crop-yield records from 1997 to 2020).',
  'Real-world agricultural conditions may differ from the dataset. Altitude, slope and soil-moisture data are not available.',
]

export default function AboutPage() {
  return (
    <div className="container page">
      <header className="page-header">
        <p className="eyebrow">About the project</p>
        <h1>Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions</h1>
        <p className="page-header__lead">
          A final-year B.Tech Computer Science major project. <strong>TerraWise</strong> is the name of its web interface.
        </p>
      </header>

      <div className="about-grid">
        <section className="card about-card">
          <h2>Project objective</h2>
          <p>
            The project aims to support cultivation decisions in hilly regions using historical agricultural
            data and machine learning. Farming in hilly and mountainous states faces small terraced plots,
            variable rainfall and limited access to advice. TerraWise brings three simple tools together:
            which crop suits the conditions, how much yield to expect, and whether irrigation may be needed.
          </p>
        </section>

        <section className="card about-card">
          <h2>Methodology</h2>
          <ol className="method-list">
            {METHODOLOGY.map((step) => <li key={step}>{step}</li>)}
          </ol>
        </section>

        <section className="card about-card">
          <h2>Technologies used</h2>
          {TECHNOLOGIES.map((group) => (
            <div key={group.group} className="tech-group">
              <h3>{group.group}</h3>
              <ul className="chip-list">
                {group.items.map((item) => <li key={item} className="chip">{item}</li>)}
              </ul>
            </div>
          ))}
        </section>

        <section className="card about-card about-card--accent">
          <h2>Important scope note</h2>
          <ul className="rule-list">
            {SCOPE_NOTES.map((note) => <li key={note}>{note}</li>)}
          </ul>
        </section>

        <section className="card about-card about-card--wide">
          <h2>System architecture</h2>
          <p className="architecture">
            <span>React frontend (this website)</span>
            <span aria-hidden="true">→</span>
            <span>JSON over HTTP</span>
            <span aria-hidden="true">→</span>
            <span>FastAPI backend + Pydantic validation</span>
            <span aria-hidden="true">→</span>
            <span>Trained models (Joblib) and irrigation rules</span>
          </p>
          <p>
            The backend runs at <code>{API_BASE_URL}</code>. Its interactive API documentation is available at{' '}
            <a href={`${API_BASE_URL}/docs`} target="_blank" rel="noreferrer">{API_BASE_URL}/docs</a>.
          </p>
        </section>
      </div>
    </div>
  )
}
