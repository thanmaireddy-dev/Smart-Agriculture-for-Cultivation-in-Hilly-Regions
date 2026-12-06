// Home / landing page: hero, the three features, how the system works, and dataset facts.
import TerraceIllustration from '../components/TerraceIllustration.jsx'
import { ArrowIcon, ChartIcon, DropIcon, SproutIcon } from '../components/Icons.jsx'
import { datasetFacts } from '../data/modelResults.js'

const FEATURES = [
  {
    title: 'Crop Recommendation',
    href: '#/crop-recommendation',
    Icon: SproutIcon,
    text: 'Enter soil nutrients (N, P, K), pH, temperature, humidity and rainfall. A Random Forest classifier suggests the most suitable of 22 crops.',
    tag: 'Machine learning · Classification',
  },
  {
    title: 'Crop-Yield Prediction',
    href: '#/yield-prediction',
    Icon: ChartIcon,
    text: 'Choose a crop, state and season and enter area, rainfall, fertilizer and pesticide. A Random Forest regressor estimates yield in tonnes per hectare.',
    tag: 'Machine learning · Regression',
  },
  {
    title: 'Irrigation Guidance',
    href: '#/irrigation-guidance',
    Icon: DropIcon,
    text: 'Enter rainfall, temperature and humidity. Transparent rules derived from the dataset give indicative advice on water demand.',
    tag: 'Rule-based decision support',
  },
]

const WORKFLOW = [
  { step: 'Agricultural Data', text: 'Two public datasets: crop recommendation and Indian crop yield.' },
  { step: 'Data Preprocessing', text: 'Cleaning, encoding, per-hectare features and train/test splits.' },
  { step: 'Machine Learning', text: 'Random Forest and XGBoost models trained and compared.' },
  { step: 'Decision Support', text: 'A FastAPI backend serves predictions and rule-based guidance.' },
  { step: 'User Dashboard', text: 'This web interface collects inputs and explains the results.' },
]

export default function HomePage() {
  return (
    <>
      {/* Hero section */}
      <section className="hero">
        <div className="container hero__inner">
          <div className="hero__text">
            <p className="eyebrow">Intelligent Agriculture. Informed Decisions.</p>
            <h1 className="hero__title">
              Cultivate Smarter.<br /><em>Grow with Confidence.</em>
            </h1>
            <p className="hero__lead">
              An intelligent agricultural decision-support system that uses machine learning and
              agricultural data to help users make informed cultivation decisions.
            </p>
            <div className="hero__actions">
              <a href="#/crop-recommendation" className="button button--primary">
                Explore Predictions <ArrowIcon />
              </a>
              <a href="#/about" className="button button--ghost">Learn About the System</a>
            </div>
          </div>
          <figure className="hero__art">
            <TerraceIllustration className="hero__illustration" />
          </figure>
        </div>
      </section>

      {/* Feature overview */}
      <section className="section">
        <div className="container">
          <div className="section-heading">
            <p className="eyebrow">What TerraWise does</p>
            <h2>Three tools, one decision-support system</h2>
          </div>
          <div className="feature-grid">
            {FEATURES.map(({ title, href, Icon, text, tag }) => (
              <a key={title} href={href} className="feature-card">
                <span className="feature-card__icon"><Icon /></span>
                <h3>{title}</h3>
                <p>{text}</p>
                <span className="feature-card__tag">{tag}</span>
                <span className="feature-card__link">Open <ArrowIcon /></span>
              </a>
            ))}
          </div>
        </div>
      </section>

      {/* How it works */}
      <section className="section section--sand">
        <div className="container">
          <div className="section-heading">
            <p className="eyebrow">How it works</p>
            <h2>From public data to an informed decision</h2>
          </div>
          <ol className="workflow">
            {WORKFLOW.map((item, index) => (
              <li key={item.step} className="workflow__step">
                <span className="workflow__number">{String(index + 1).padStart(2, '0')}</span>
                <h3>{item.step}</h3>
                <p>{item.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Dataset facts */}
      <section className="section">
        <div className="container">
          <div className="section-heading">
            <p className="eyebrow">The data behind the models</p>
            <h2>Dataset facts</h2>
            <p className="section-heading__note">
              These numbers describe the size of the public datasets used for training and testing.
              They are not numbers of farms or farmers, and the states describe where the historical
              records come from, not live coverage.
            </p>
          </div>
          <dl className="stats">
            {datasetFacts.map((fact) => (
              <div key={fact.label} className="stats__item">
                <dt>{fact.label}</dt>
                <dd>
                  <span className="stats__value">{fact.value}</span>
                  <span className="stats__note">{fact.note}</span>
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </>
  )
}
