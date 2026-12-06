# Phase 5: Frontend Development, Dashboard Design, System Integration & Final Testing

**Project:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
**Web application:** TerraWise · *Intelligent Agriculture. Informed Decisions.*
**Code:** `frontend/` (React + Vite), connected to the Phase 4 FastAPI backend in `backend/`

---

## 1. Frontend architecture

```text
Browser (TerraWise, http://127.0.0.1:5173)
  │  user fills a form → client-side validation (utils/validation.js)
  │  api.js sends JSON with fetch()
  ▼
FastAPI backend (http://127.0.0.1:8000)          ← unchanged from Phase 4
  │  Pydantic validation (schemas.py) → service → trained model / rules
  ▼
JSON response → api.js → page shows the real result (or a readable error)
```

| Choice | Reason |
|---|---|
| **React 19 + Vite 8** | No frontend existed. React is component-based and widely taught; Vite needs almost no configuration and starts in under a second. Next.js was not used because the app needs no server-side rendering, and a plain single-page app is easier to explain. |
| **Hash navigation** (`#/yield-prediction`) | Six pages without a router library. `App.jsx` reads `window.location.hash` and shows the matching page. Works when opened from any static server. |
| **Plain CSS** (`src/styles.css`) | One stylesheet with CSS variables for the palette. No UI framework, so every style is visible and explainable. |
| **Only 4 runtime dependencies** | `react`, `react-dom`, `@fontsource/playfair-display`, `@fontsource/dm-sans`. Fonts are bundled so the demo works without internet. Charts are simple HTML/CSS bars; no chart library. |

## 2. Design system and colour palette

| Token | HEX | Used for |
|---|---|---|
| Warm Beige | `#F4EBDD` | Page background |
| Cream | `#FBF8F1` | Cards, form panels |
| Soft Sand | `#E8DDCB` | "How it works" band, meters, tracks |
| Deep Plum | `#45243F` | Navbar, headings, primary buttons, metric tiles, Random Forest bars |
| Rich Maroon | `#702C43` | Italic hero line, secondary buttons, links, foreground hill |
| Antique Gold | `#B89555` | Thin borders, card top rules, icons, focus ring, XGBoost bars |
| Dark gold (text) | `#85652C` | Small uppercase labels (gold text needs this darker shade for contrast) |
| Muted Plum | `#795C73` | Distant hills in the illustration, dashed placeholders |
| Dark Text | `#30262D` | Body text |
| Muted Text | `#6B6165` | Help text (slightly darker than the suggested `#766D70` to reach 4.5:1 on beige) |
| Success / Warning / Error | `#3D7355` / `#9A5B12` / `#9E3838` | Status, always with an icon and text |

**Typography:** Playfair Display (hero, page and section titles, large numbers) + DM Sans (navigation, forms, buttons, body).
**Shape and depth:** 14 px card radius, pill buttons, soft two-layer shadows, 1–3 px gold rules. No glassmorphism, one subtle gradient (sky in the illustration and the confidence meter).
**Imagery:** an original SVG illustration of terraced hills (`components/TerraceIllustration.jsx`) drawn in the palette. External photo hosts were not used so the page loads reliably offline during a demo.

## 3. Component structure

| File | Responsibility |
|---|---|
| `src/main.jsx` | Loads fonts and CSS, renders `<App />` |
| `src/App.jsx` | List of pages (`ROUTES`), hash navigation, `/health` polling every 20 s, layout |
| `src/config.js` | `API_BASE_URL` from `VITE_API_BASE_URL`, start command, timeouts |
| `src/api.js` | `getHealth`, `recommendCrop`, `predictYield`, `getIrrigationGuidance`; converts every failure into an `ApiError` |
| `src/utils/usePrediction.js` | Shared hook: idle → loading → success/error, blocks double submission, scrolls the result into view on mobile |
| `src/utils/validation.js` | Required / number / min / max checks with the backend's limits |
| `src/utils/format.js` | Capitalising, number formatting (Indian grouping), first-sentence split |
| `src/data/categories.json` | 53 crops, 6 seasons, 30 states (from `models/model_metadata.json`), 11 hilly states, 22 recommendation crops |
| `src/data/modelResults.js` | Verified Phase 3 metrics, feature importance, dataset facts, with sources |
| `components/Navbar.jsx`, `HealthStatus.jsx`, `Footer.jsx` | Navigation, backend status badge, footer |
| `components/FormFields.jsx` | `NumberField`, `SelectField` with label, unit, help and error wired via `aria-describedby` |
| `components/Feedback.jsx` | `SubmitButton` (spinner), `ErrorPanel`, `BackendNotice`, `ResultPlaceholder`, `PageHeader` |
| `components/Icons.jsx`, `TerraceIllustration.jsx` | Inline SVG icons and hero illustration |
| `pages/HomePage.jsx` | Hero, three feature cards, workflow, dataset facts |
| `pages/CropRecommendationPage.jsx` | Form + `CropRecommendationResult` |
| `pages/YieldPredictionPage.jsx` | Form + `YieldPredictionResult` |
| `pages/IrrigationPage.jsx` | Form + `IrrigationResult` |
| `pages/ModelInsightsPage.jsx` | Metrics, confusion matrix, model comparison, feature importance |
| `pages/AboutPage.jsx` | Title, objective, methodology, technologies, scope, architecture |

## 4. API integration

The backend address is set in **one** place: `frontend/.env` → `VITE_API_BASE_URL` (template `.env.example`), read by `src/config.js`. All requests go through `src/api.js`; pages never call `fetch` directly (checked by `tests/test_phase5_frontend.py`).

| Frontend function | Request | Fields displayed |
|---|---|---|
| `getHealth()` | `GET /health` | `status`, `models_loaded`, `selected_yield_model` → status badge |
| `recommendCrop(input)` | `POST /api/crop-recommendation` | `recommended_crop`, `model_confidence`, `message`, `out_of_training_range`, `model_used` |
| `predictYield(input)` | `POST /api/yield-prediction` | `predicted_yield`, `unit`, `model_used`, `crop`, `state`, `season`, `is_hilly_region`, `fertilizer_per_ha`, `pesticide_per_ha`, `message` |
| `getIrrigationGuidance(input)` | `POST /api/irrigation-guidance` | `irrigation_advice`, `water_demand_level`, `rules_applied`, `factors_considered`, `note` |

**Error handling in `api.js`:**

| Situation | Message shown |
|---|---|
| Server not reachable (fetch throws) | "Cannot reach the backend at … Start it … with: python -m uvicorn …" |
| No answer within 30 s | "The backend took too long to respond." |
| 400 unsupported crop/state/season | Backend's message, e.g. "Unsupported crop 'X'." + shortened list of supported values |
| 422 invalid input | "The backend rejected some inputs" + the backend's per-field details |
| 503 model not loaded | "The required model is not loaded on the backend …" |
| 500 / other | "The backend reported an error (HTTP 500)." (no stack trace is ever shown) |
| Empty or non-JSON body | "The backend returned an empty or unreadable response." |

**Backend status badge** (top bar, visible on every screen size): *Checking backend…*, *Backend connected* (all models loaded), *Model unavailable* (`status: degraded`, lists the missing model), *Backend disconnected*. A dot colour plus text; never colour alone. When disconnected or degraded, each tool page also shows a notice with the start command.

No backend code was changed in Phase 5. CORS was already enabled in Phase 4.

## 5. Form validation

Two layers:
1. **Browser** (`utils/validation.js`): required fields, must be a number, min/max. The limits are copied from `backend/schemas.py`, and `test_client_validation_matches_backend_limits` fails if they ever differ. Errors appear under each field (`role="alert"`, red border, ⚠ text).
2. **Backend** (Pydantic, unchanged): the final authority. Its 400/422 answers are displayed as described above.

| Field | Rule (= backend) | Help text shown |
|---|---|---|
| N, P, K | 0–500 | Dataset range (0–140, 5–145, 5–205) |
| Temperature | −20 to 60 °C | Dataset range 8.8–43.7 °C |
| Humidity | 0–100 % | |
| Soil pH | 0–14 | Dataset range 3.5–9.9 |
| Rainfall (crop / irrigation) | 0–5,000 mm | Dataset range 20.2–298.6 mm / thresholds 65 and 125 mm |
| Crop, state, season (yield) | must be one of the trained categories | Dropdowns only offer those |
| Area | > 0 ha | |
| Annual rainfall | 0–15,000 mm | Dataset range 301–6,553 mm |
| Fertilizer, pesticide | ≥ 0 kg (totals, not per ha) | |
| Irrigation crop | optional, one of 22 crops | |

Dataset ranges are hints only. Values outside them are allowed (the backend accepts them and the crop result lists them under "outside the training data range").

## 6. Prediction workflows

Every page follows the same steps (implemented once in `usePrediction`):
1. Validate in the browser; stop if invalid.
2. Button disabled, spinner and "Analysing conditions… / Predicting yield… / Applying rules…" shown. A second click is ignored (verified: one request for a double click).
3. Send the real input to the endpoint.
4. Show the result card (success) or the error panel (error).
5. "Try another prediction" / "Reset" clears form and result.

"Use sample values" fills the form with real dataset inputs (crop: first rice row of `crop_recommendation.csv`; yield: Maize, Uttarakhand, Kharif 2019 from `crop_yield.csv`; irrigation: the Phase 4 example). It only fills inputs; the result still comes from the backend.

## 7. Confusion matrix display

- Image: `docs/figures/confusion_matrix_crop_recommendation.png` copied **unchanged** to `frontend/public/figures/` (byte-identical, checked by a test). 22 × 22, actual crop on the vertical axis, predicted crop on the horizontal axis, 2250 × 1950 px.
- Shown in a card; selecting it opens a large `<dialog>` view, plus an "Open full-size image" link.
- Explanation beside it: diagonal = correct, off-diagonal = misclassified, 438 of 440 correct, 2 errors (blackgram → maize, rice → jute), and the required note on held-out test data.
- Detailed alt text describes the matrix for screen-reader users.

## 8. Model insights

- **Crop recommendation:** Random Forest Classifier, 7 features, 22 classes, accuracy 99.55 %, macro precision 0.9957, recall 0.9955, F1 0.9955, labelled as Phase 3 held-out test results.
- **Yield model comparison:** two small-multiple bar charts (hilly states, all India), bars scaled per metric so MAE, RMSE and R² are never mixed on one axis, values printed beside every bar, a legend, plus the full table. Random Forest (plum) is better on all six numbers.
- **Feature importance:** horizontal bars for the 7 crop-model features (23.0 % rainfall … 5.1 % pH), with the note that importance is not causation. No yield-model importance values are shown.
- All numbers live in `src/data/modelResults.js`; `test_displayed_metrics_match_metadata` compares them with `models/model_metadata.json`.

## 9. Responsive design

| Width | Layout |
|---|---|
| > 1260 px | Full menu in the top bar; form and result side by side (result card stays in view while scrolling) |
| 901–1260 px | Menu collapses to a ☰ button; status badge stays visible |
| ≤ 900 px | Single column: hero image above text, form above result, charts and cards stacked; result scrolls into view after submitting |
| ≤ 600 px | One form column, full-width 46 px tall buttons, short status label ("Connected"/"Offline") with the full text kept for screen readers |

Verified in a real browser at 1920, 1440, 1280, 1000, 820 and 390 px: no horizontal overflow on any page.

**Accessibility:** labels tied to inputs, help/errors linked with `aria-describedby`, `aria-invalid`, `aria-live` result areas, skip link, `aria-current` on the active page, visible gold focus ring, icon + text for every status, `prefers-reduced-motion` respected, alt text on the illustration and matrix.

## 10. Testing performed

### Automated tests (`python -m pytest tests -v`)

| Suite | Result |
|---|---|
| Phase 1 (`test_phase1_deliverables.py`) | 5 / 5 passed (the `.gitignore` failure is fixed) |
| Phase 2 (`test_phase2_deliverables.py`) | 8 / 8 passed |
| Phase 3 (`test_phase3_deliverables.py`) | 6 / 6 passed |
| Phase 4 (`test_phase4_backend.py`) | 17 / 17 passed |
| Phase 5 (`test_phase5_frontend.py`) | 9 / 9 passed |
| **Total** | **45 / 45 passed** |

Phase 5 tests: frontend structure; API URL in one place and no `fetch` in pages; real endpoints used; dropdown categories = model's one-hot columns; every displayed response field exists in the backend schema; client limits = Pydantic limits; confusion matrix image identical to the original and CSV = 438/440; displayed metrics = `model_metadata.json`; CORS preflight from `http://127.0.0.1:5173` accepted and a real prediction returned.

### Browser end-to-end check (`tests/e2e_browser_check.py`)

Run against the real backend (uvicorn, port 8000) and the real frontend (`npm run dev`, port 5173) in headless Chrome: **39 / 39 checks passed**, including:

| Test | What was checked |
|---|---|
| Home and navigation | Hero renders, all six menu links open the right page, mobile ☰ menu navigates |
| Health | Badge shows "Backend connected" from `/health` |
| 1 · Crop recommendation | Sample input → **Rice, 90 % confidence**, identical to a direct API call; one request for a double click |
| 2 · Yield prediction | Maize / Uttarakhand / Kharif sample → **1.49 tonnes per hectare**, identical to the API; unit, "Random Forest Regressor" and "Hilly region: Yes" shown |
| 3 · Irrigation guidance | 45 mm, 31 °C, 50 %, maize → "Irrigation may be required.", "Higher water demand", all 4 rules and the limitation note, identical to the API |
| 4 · Invalid input | Empty crop form → 7 errors; pH 15 rejected; empty yield form → 7 errors; area 0 rejected; humidity 120 rejected; unsupported crop "Dragonfruit" sent to the real backend → its HTTP 400 message shown |
| 5 · Backend unavailable | Requests blocked → "Backend disconnected", start command shown, prediction fails with a clear message. Also done for real: uvicorn was stopped, the badge and error appeared, uvicorn was restarted and the badge returned to "Backend connected" |
| Model insights | Confusion matrix loads at 2250 × 1950 and opens enlarged; 19 chart bars and the 6-row table present |
| Responsive | No horizontal overflow at 390 px on all six pages |
| Console | No browser console errors |

The README commands were verified on a clean copy of `frontend/` (`npm install`, `npm run dev`, `npm run build`).

## 11. Known limitations

- **Data, not sensors:** inputs are typed by the user; no live weather, soil-moisture or IoT data.
- **Crop recommendation** reflects one public dataset of 2,200 rows; its 99.55 % accuracy is on held-out rows of the same dataset, not field trials. The model always returns one of its 22 crops.
- **Yield prediction** is state-level and historical (1997–2020); no altitude, slope, soil or variety information. All-India accuracy (R² 0.637) is lower than hilly-state accuracy (R² 0.945). Inputs far outside the historical range are less reliable.
- **Irrigation guidance** is rule-based and indicative; thresholds are dataset quartiles, not field-calibrated; no water quantity or schedule.
- The yield-model category lists are taken from `model_metadata.json` because the backend has no endpoint that lists them; a test keeps them in sync.
- The app is designed to run locally (two terminals). Deployment, user accounts and a database are out of scope by design.
- The hero image is an illustration, not a photograph.

## Screenshots

Taken from the running application (real backend responses) and stored in `docs/figures/phase5_screenshots/`: `01_home.png`, `02_crop_recommendation.png`, `03_yield_prediction.png`, `04_irrigation_guidance.png`, `05_model_insights.png`, `06_mobile_home.png`.
