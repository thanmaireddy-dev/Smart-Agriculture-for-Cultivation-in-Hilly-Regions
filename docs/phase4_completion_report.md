# Phase 4 Completion Report

**Project:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
**Phase:** 4, Backend API & Decision Support Engine (Phase 5 not started)

---

## A. Files created or modified

| File | Status | Purpose |
|---|---|---|
| `backend/main.py` | Rewritten | FastAPI app, 5 endpoints, model loading at startup, uniform error handling (no stack traces to clients) |
| `backend/schemas.py` | Rewritten | Pydantic validation: strict types, no NaN/Infinity, ranges, extra fields (e.g. `Production`) rejected |
| `backend/model_loader.py` | Rewritten | Loads 3 models + metadata once, checks feature order against each fitted model, `SELECTED_YIELD_MODEL` setting; `/health` no longer reloads the 130 MB model on every call |
| `backend/services/crop_recommendation.py` | Rewritten | Training-order input, prediction + model confidence, out-of-training-range warning |
| `backend/services/yield_prediction.py` | Rewritten | Category check, per-hectare features, 95-column one-hot row, `expm1()` back to t/ha |
| `backend/services/irrigation_guidance.py` | Rewritten | Rules with thresholds taken from dataset quartiles, optional crop comparison, `rules_applied` explanation |
| `backend/README.md` | Rewritten | Short backend guide |
| `src/generate_confusion_matrix.py` | Rewritten | Uses `confusion_matrix()` + `ConfusionMatrixDisplay`, viva-style comments, runs from any folder |
| `docs/figures/confusion_matrix_crop_recommendation.png`, `crop_rec_confusion_matrix.png`, `confusion_matrix_data.csv` | Regenerated | Same values as before; clearer labels |
| `docs/confusion_matrix_explanation.md` | Rewritten | Interpretation; corrected N/P/K values of the two misclassified records |
| `docs/phase3_model_development.md` | Small edit | Figure now points to the Phase 4 confusion matrix + explanation |
| `docs/phase4_backend_development.md` | Rewritten | Full Phase 4 documentation (14 required sections) |
| `docs/phase4_completion_report.md` | New | This report |
| `tests/test_phase4_backend.py` | Rewritten | 17 tests covering all 14 required checks with real models |
| `README.md` | Updated | Phase 4 run instructions, endpoint table |
| `requirements.txt` | Updated | `scikit-learn==1.5.2` (version the models were saved with), `pytest` added |

Not changed: trained models, datasets, Phase 1-3 source code and tests.

## B. Backend architecture

Frontend sends JSON → `main.py` endpoint → `schemas.py` validates (bad input stops here with 422) → service in `services/` builds the model input in the exact training column order → model already in memory from `model_loader.py` predicts → service builds a readable JSON response → frontend.

## C. Model integration

| Model | File | How it is used |
|---|---|---|
| Crop recommendation RF Classifier | `models/crop_recommendation_rf.joblib` | 7 inputs in order `N, P, K, temperature, humidity, ph, rainfall` → crop + probability |
| Yield RF Regressor (**selected**) | `models/crop_yield_rf.joblib` | 95 columns → log1p(yield) → `expm1()` → t/ha |
| Yield XGBoost Regressor | `models/crop_yield_xgboost.joblib` | Loaded and verified; switchable via `SELECTED_YIELD_MODEL` |

Verification done before integration: all 3 files load; saved feature lists equal the fitted models' internal column order; `Production` and `Crop_Year` are absent; target transformation is `log1p`/`expm1`.

Phase 3 regression metrics were **recalculated** on the unchanged 2016-2020 test sets (no retraining) and match `model_metadata.json` exactly:

| Test set | Model | MAE (t/ha) | RMSE (t/ha) | R² |
|---|---|---|---|---|
| Hilly (1,318 rows) | Random Forest | 0.504 | 1.725 | 0.945 |
| Hilly (1,318 rows) | XGBoost | 0.833 | 2.345 | 0.898 |
| All India (4,252 rows) | Random Forest | 1.362 | 8.250 | 0.637 |
| All India (4,252 rows) | XGBoost | 1.789 | 8.724 | 0.594 |

Random Forest is better on every metric, so it is the selected model.

## D. API endpoints

| Method | URL | Required inputs | Output |
|---|---|---|---|
| GET | `/` | none | title, version, list of endpoints |
| GET | `/health` | none | `status` (healthy/degraded), `models_loaded`, `selected_yield_model` |
| POST | `/api/crop-recommendation` | `N, P, K` (≥0), `temperature` (°C), `humidity` (0-100), `ph` (0-14), `rainfall` (≥0) | `recommended_crop`, `model_confidence`, `message`, `out_of_training_range` |
| POST | `/api/yield-prediction` | `crop, state, season` (must be known to the model), `area` (>0 ha), `annual_rainfall` (mm), `fertilizer` (kg), `pesticide` (kg) | `predicted_yield`, `unit` = "tonnes per hectare", `model_used`, `is_hilly_region`, derived per-ha values, `message` |
| POST | `/api/irrigation-guidance` | `rainfall` (mm), `temperature` (°C), `humidity` (%), optional `crop` | `irrigation_advice`, `water_demand_level`, `rules_applied`, `factors_considered`, `note` |

Errors: 400 unsupported category, 422 invalid input, 503 model not loaded, 500 generic internal error. All as `{"success": false, "error": ..., "details": [...]}`.

## E. Confusion matrix

- **Status:** already existed; **verified** and the script **rewritten** for clarity. Regenerated values are identical.
- **Dimensions:** 22 x 22, all 22 crops in the model's class order.
- **Data:** held-out test set, 440 rows (20 per crop). Training data not used.
- **Correct:** 438 (diagonal). **Misclassified:** 2 (1 blackgram → maize, 1 rice → jute). Accuracy 99.55%.
- **Visualization:** `docs/figures/confusion_matrix_crop_recommendation.png` (CSV: `docs/figures/confusion_matrix_data.csv`).
- **Interpretation:** rows = actual crop, columns = predicted crop, diagonal = correct, off-diagonal = errors. For rice: TP 19, FN 1, FP 0, TN 420 (recall 95%, precision 100%). Both errors had the correct crop as the model's second choice and involve crops with similar rainfall/humidity in the dataset. Full text: `docs/confusion_matrix_explanation.md`.
- **Commented code:** `src/generate_confusion_matrix.py`.
- **Correction found:** the earlier explanation quoted wrong N/P/K values for the two misclassified records; fixed using the actual test rows.

## F. Irrigation guidance

Thresholds from the crop recommendation dataset (2,200 rows): low rainfall < 65 mm (25th pct), high rainfall ≥ 125 mm (75th pct), high temperature ≥ 29 °C (75th pct), low humidity < 60% (25th pct). The direction of each effect (heat and dry air raise water demand, rain lowers it) follows FAO Irrigation and Drainage Paper 56; no numbers are taken from it.

Rules: (1) high rainfall → irrigation may be reduced; (2) low rainfall plus heat or dry air → irrigation may be required; (3) low rainfall only → monitor, may be required; (4) heat and dry air → water demand may increase; (5) otherwise → monitor soil moisture. Optional crop: rainfall compared with that crop's dataset average.

Limitations: no soil moisture, evapotranspiration, soil type, slope or crop stage data; thresholds are statistical, not field-calibrated; no water quantity or schedule is given.

## G. Testing

| Suite | Result |
|---|---|
| Phase 4 (`tests/test_phase4_backend.py`) | **17 / 17 passed** |
| Phase 3 regression | 6 / 6 passed |
| Phase 2 regression | 8 / 8 passed |
| Phase 1 regression | 4 / 5 passed |

Unresolved: `test_phase1_deliverables.py::test_project_structure` fails only because `.gitignore` is not present in the project copy used for this phase. It is not a code fault; add a `.gitignore` (or check it exists in the original folder) and it passes.

All suites were run with scikit-learn 1.5.2 (pinned) and also with scikit-learn 1.9.1: same results.

## H. How to run

From the project root:

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000/docs (interactive docs) and http://127.0.0.1:8000/health.

Tests: `python -m pytest tests -v`
Confusion matrix: `python src/generate_confusion_matrix.py`

## I. Remaining work (not implemented, by design)

- Frontend web interface and dashboard (Phase 5).
- End-to-end frontend-backend testing and demo preparation (Phase 5).
- Authentication, database, cloud deployment, mobile app, IoT sensors, disease detection, advanced irrigation prediction (out of scope).
- No endpoint lists the supported crops/states/seasons; the frontend can hard-code them from `models/model_metadata.json` or read them from the 400 error details.

## J. Phase 5 readiness

**Ready.** All 5 endpoints work with the real models, CORS is enabled for a frontend on another port, request/response formats are documented at `/docs`, and errors have one consistent JSON shape that a frontend can display directly.
