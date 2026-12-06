# Phase 5 Completion Report

**Project:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
**Phase:** 5, Frontend, Dashboard, Integration & Final Testing (final phase)

## A. Final application overview
TerraWise is a web application in which a user can (1) get a crop recommendation from soil nutrients and climate, (2) estimate crop yield in tonnes per hectare for a crop, state and season, and (3) get indicative irrigation guidance. Every result comes from the real FastAPI backend: the Random Forest classifier, the Random Forest regressor (XGBoost kept and switchable) and the rule engine. A Model Insights page presents the verified Phase 3 evaluation, including the real 22 × 22 confusion matrix, and an About page explains the project.

## B. UI design
Warm beige and cream backgrounds, deep plum for the navigation, headings and primary actions, rich maroon for accents and secondary buttons, antique gold for fine borders, rules, icons and the focus ring. Playfair Display for headings, DM Sans for all interface text, both bundled locally. Generous whitespace, 14 px rounded cards with soft shadows, pill buttons, an original terraced-hills SVG illustration in the same palette. Green is used only as a small status colour. See `docs/phase5_frontend_and_integration.md` §2.

## C. Files created and modified
| File | Status | Purpose |
|---|---|---|
| `frontend/` (package.json, vite.config.js, index.html, .env.example, .gitignore, public/) | New | React + Vite application, favicon, copy of the confusion matrix |
| `frontend/src/App.jsx`, `main.jsx`, `config.js`, `api.js`, `styles.css` | New | Shell and navigation, single API URL, all backend calls, design system |
| `frontend/src/pages/*.jsx` (6) | New | Home, Crop Recommendation, Yield Prediction, Irrigation Guidance, Model Insights, About |
| `frontend/src/components/*.jsx` (7) | New | Navbar, HealthStatus, Footer, FormFields, Feedback, Icons, TerraceIllustration |
| `frontend/src/utils/*.js` (3), `src/data/*` (2) | New | Validation, request-state hook, formatting; model categories and verified results |
| `tests/test_phase5_frontend.py` | New | 9 consistency tests |
| `tests/e2e_browser_check.py` | New | 39-check browser end-to-end script |
| `.gitignore` | New | Fixes the Phase 1 structure test; ignores caches, `.env`, `node_modules/`, `dist/` |
| `docs/phase5_frontend_and_integration.md`, `docs/phase5_completion_report.md` | New | Phase 5 documentation and this report |
| `README.md` | Updated | Quick start, Phase 5 setup, run commands, troubleshooting; corrected the yield inputs (no `Production`) and the irrigation description |

Not changed: backend code, trained models, datasets, Phase 1–4 code and tests.

## D. Functional features
- **Crop recommendation:** 7 inputs → `POST /api/crop-recommendation` → crop name, model confidence meter, backend message, out-of-range warnings, input summary, disclaimer.
- **Yield prediction:** crop/state/season dropdowns (only trained categories; hilly states first) + area, annual rainfall, total fertilizer and pesticide → `POST /api/yield-prediction` → yield and unit, model used, hilly-region badge, derived per-hectare values, input summary, estimate disclaimer.
- **Irrigation guidance:** rainfall, temperature, humidity, optional crop → `POST /api/irrigation-guidance` → water-demand indicator (icon + text), advice headline, rules applied, factors considered, input summary, limitation note.

## E. Backend integration
Connected: `GET /health` (status badge, every 20 s), `POST /api/crop-recommendation`, `POST /api/yield-prediction`, `POST /api/irrigation-guidance`. The API docs link uses `GET /docs`. No predictions are hard-coded or simulated.

## F. Confusion matrix
The real 22 × 22 matrix from Phase 3/4 is displayed (byte-identical copy, all 22 classes, actual on the vertical axis, predicted on the horizontal axis), with zoom, full-size link and the explanation: 438 of 440 correct, 2 misclassified.

## G. Testing results
| Suite | Passed | Failed |
|---|---|---|
| Phase 1 | 5 | 0 |
| Phase 2 | 8 | 0 |
| Phase 3 | 6 | 0 |
| Phase 4 | 17 | 0 |
| Phase 5 | 9 | 0 |
| **Pytest total** | **45** | **0** |
| Browser end-to-end check | 39 | 0 |

## H. End-to-end verification
See `docs/phase5_frontend_and_integration.md` §10: three workflows through the running frontend matched direct API calls (Rice 90 %; 1.49 t/ha with hilly status; "Irrigation may be required", higher demand), invalid inputs and a real backend 400 were shown clearly, the backend was stopped and restarted with the UI reacting correctly, layouts were checked from 1920 px down to 390 px, and there were no console errors.

## I. Known limitations
See `docs/phase5_frontend_and_integration.md` §11.

## J. How to run
```bash
# Terminal 1 (project root)
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
# Terminal 2
cd frontend
npm install
npm run dev
```
Open http://127.0.0.1:5173 · API docs http://127.0.0.1:8000/docs

## K. Final project status
Ready for the college project demonstration.

## L. Faculty demonstration guide
1. **Introduce** (Home): the problem in hilly regions, the three tools, the workflow strip, and the dataset facts (dataset sizes, not farms). Point to "Backend connected".
2. **Crop recommendation:** "Use sample values" → Recommend → Rice, 90 % confidence. Then enter N 20, P 130, K 200, 22 °C, humidity 92 %, pH 6, rainfall 110 mm → Apple, 100 % (a typical hill crop), to show the model reacts to the inputs. Enter pH 15 to show validation.
3. **Yield prediction:** sample (Maize, Uttarakhand, Kharif) → 1.49 t/ha, Random Forest, hilly region Yes; explain per-hectare features and that it is an estimate.
4. **Irrigation guidance:** sample → "Irrigation may be required", higher demand, the rules list; stress it is rule-based and indicative.
5. **Model insights:** accuracy tiles, open the confusion matrix (diagonal vs the two errors), RF vs XGBoost charts, feature importance (not causation).
6. **Architecture and conclusion** (About): React → FastAPI + Pydantic → Joblib models; open http://127.0.0.1:8000/docs; mention limitations and that tests (45 + 39 checks) pass. Optional: stop the backend to show the disconnected state.
