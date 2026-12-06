# Phase 4: Backend API & Decision Support Engine

**Project:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
**Phase scope:** a small, working, explainable backend that connects the trained Phase 3 models to the Phase 5 frontend. No frontend work is done in this phase.

---

## 1. Backend architecture

```
Phase 5 web page
      |  JSON request (HTTP POST)
      v
backend/main.py ............ FastAPI app: endpoints + error handling
      |
      v
backend/schemas.py ......... Pydantic checks the input (types, ranges, missing fields)
      |                      -> invalid input stops here with HTTP 422
      v
backend/services/*.py ...... builds the model input in the training column order
      |
      v
backend/model_loader.py .... models already in memory (loaded once at startup)
      |
      v
prediction -> service builds a readable response -> JSON back to the web page
```

The irrigation endpoint follows the same path but uses simple rules instead of a model.

## 2. Why FastAPI?

- The whole project is in Python, and the models are Python objects (scikit-learn, XGBoost), so a Python backend can call them directly.
- FastAPI uses **Pydantic** for input validation, so the checks are written once as a class instead of many `if` statements.
- It generates interactive documentation at `/docs` automatically, which is useful for testing and for the viva demo.
- It needs only two extra packages (`fastapi`, `uvicorn`) and very little code.

Flask would also work, but it needs extra libraries for validation and documentation.

## 3. Files

| File | Purpose |
|---|---|
| `backend/main.py` | Creates the FastAPI app, loads models at startup, defines the 5 endpoints and the error handlers. |
| `backend/schemas.py` | Pydantic request/response classes. All input validation rules live here. |
| `backend/model_loader.py` | Loads the 3 models and metadata once, checks feature order, keeps them in memory. Holds the `SELECTED_YIELD_MODEL` setting. |
| `backend/services/crop_recommendation.py` | Arranges the 7 inputs in training order and calls the Random Forest Classifier. |
| `backend/services/yield_prediction.py` | Validates crop/state/season, computes per-hectare features, one-hot encodes, predicts, applies `expm1()`. |
| `backend/services/irrigation_guidance.py` | Rule-based irrigation advice with dataset-derived thresholds. |
| `src/generate_confusion_matrix.py` | Builds, saves and explains the 22 x 22 confusion matrix. |
| `tests/test_phase4_backend.py` | 17 automated tests for the API and the confusion matrix. |

## 4. Model verification (done before integration)

| Model file | Type | Inputs | Target |
|---|---|---|---|
| `models/crop_recommendation_rf.joblib` | RandomForestClassifier, 22 classes | N, P, K, temperature, humidity, ph, rainfall | crop label |
| `models/crop_yield_rf.joblib` | RandomForestRegressor | 95 columns (6 numeric + 53 Crop + 6 Season + 30 State one-hot) | log1p(Yield) |
| `models/crop_yield_xgboost.joblib` | XGBRegressor | same 95 columns | log1p(Yield) |

Each file is a dictionary with `model` and `feature_names`. At load time the backend checks that `feature_names` equals the column order stored inside the fitted model (`feature_names_in_` for scikit-learn, `get_booster().feature_names` for XGBoost). `Production` and `Crop_Year` are not among the features.

**Regression metrics were recalculated in Phase 4** on the unchanged held-out test sets (2016–2020), without retraining. Predictions were converted back with `expm1()` before computing the metrics. The results match `models/model_metadata.json` exactly:

| Test set | Model | MAE (t/ha) | RMSE (t/ha) | R² |
|---|---|---|---|---|
| Hilly states (1,318 rows) | **Random Forest** | **0.504** | **1.725** | **0.945** |
| Hilly states (1,318 rows) | XGBoost | 0.833 | 2.345 | 0.898 |
| All India (4,252 rows) | **Random Forest** | **1.362** | **8.250** | **0.637** |
| All India (4,252 rows) | XGBoost | 1.789 | 8.724 | 0.594 |

Random Forest is better on all six numbers, so the API uses it. The choice is one setting in `model_loader.py`:

```python
SELECTED_YIELD_MODEL = "crop_yield_rf"   # change to "crop_yield_xgboost" to switch
```

A second check confirmed that building the 95 columns the way the backend does (from raw crop/state/season text) gives exactly the same table as the Phase 2 encoded test file.

**Version note:** the models were saved with scikit-learn 1.5.2. `requirements.txt` now pins that version so the saved models load in the same library version they were created with. (A newer version, 1.9.1, was also tried and reproduced every metric above exactly, but prints a warning.)

## 5. Model loading

1. When the server starts, FastAPI runs `load_all_models()` once (the `lifespan` function in `main.py`).
2. Each `.joblib` file is loaded with `joblib.load()` and checked (`check_artifact`).
3. The models are stored in a dictionary called `_cache`. Every request reuses them; nothing is loaded per request.
4. If a file is missing or broken, the server still starts, the error is printed in the console, `/health` reports `"degraded"`, and the endpoint that needs the model returns HTTP 503 with a short message.

## 6. Crop recommendation API

`POST /api/crop-recommendation`

1. Pydantic checks all 7 values are present, numeric and finite, and within physical limits.
2. The values are put in a one-row table in the training order `N, P, K, temperature, humidity, ph, rainfall`.
3. `model.predict()` gives the crop; `model.predict_proba()` gives its probability.
4. Each input is compared with the min/max of the training data. Values outside that range are listed in `out_of_training_range` with a caution in the message (the value is still accepted, because unusual values can be real).

`model_confidence` is the share of probability that the 100 trees give to the chosen crop. It is the model's confidence, **not** a guarantee that the crop will grow well.

## 7. Crop-yield prediction API

`POST /api/yield-prediction`

1. Pydantic checks the fields; `area` must be greater than 0 (it is used as a divisor); other quantities cannot be negative. An extra field such as `Production` is rejected.
2. Crop, state and season are matched (ignoring capital letters) against the categories in the model's one-hot column names. Unknown values return **HTTP 400** with the list of valid values. They are never silently ignored, because an all-zero one-hot block would give the model a wrong input.
3. Derived features, same formulas as Phase 2: `Fertilizer_per_ha = Fertilizer / Area`, `Pesticide_per_ha = Pesticide / Area`.
4. A 95-column row is filled (one-hot columns set to 1 for the chosen crop, season and state) and ordered exactly like `feature_names`.
5. The model predicts `log1p(yield)`; the backend returns `expm1(prediction)` in **tonnes per hectare** (dataset yield = production in tonnes / area in hectares).

Supported values: 53 crops, 6 seasons (Autumn, Kharif, Rabi, Summer, Whole Year, Winter) and 30 states. Coconut is not supported because Phase 2 removed it (its yield is in nuts, not tonnes). "Other Summer Pulses" appears only in the 2016–2020 test data, so the model has no column for it and the API rejects it.

## 8. Irrigation guidance logic

`POST /api/irrigation-guidance` is **rule-based, not machine learning**. Our datasets have no soil-moisture, evapotranspiration, irrigation-volume or growth-stage data, so the system cannot calculate how much water is needed. It only gives indicative advice and never a quantity or schedule.

**Thresholds (dataset-derived)** from the 2,200-row crop recommendation dataset, whose rainfall/temperature/humidity units match the inputs:

| Condition | Rule | Source |
|---|---|---|
| Low rainfall | rainfall < 65 mm | 25th percentile = 64.6 mm |
| High rainfall | rainfall ≥ 125 mm | 75th percentile = 124.3 mm |
| High temperature | temperature ≥ 29 °C | 75th percentile = 28.6 °C |
| Low humidity | humidity < 60 % | 25th percentile = 60.3 % |

So "low" and "high" simply mean "in the lowest or highest quarter of our dataset". A test checks that these numbers still match the dataset.

**Direction of each effect (external agronomic guidance):** FAO Irrigation and Drainage Paper 56 (Allen et al., 1998) explains that crop water use rises with higher temperature and lower humidity, and that rainfall reduces irrigation need. Only this direction is used; no numbers are taken from it.

**Rules (checked in this order):**

| # | Condition | Level | Advice (summary) |
|---|---|---|---|
| 1 | High rainfall | Lower | Irrigation may be reduced due to recent rainfall; monitor soil moisture; ensure drainage. |
| 2 | Low rainfall **and** (high temperature **or** low humidity) | Higher | Irrigation may be required; conditions may increase water demand. |
| 3 | Low rainfall only | Normal | Monitor soil moisture; irrigation may be required if the soil is dry. |
| 4 | High temperature **and** low humidity (rainfall moderate) | Higher | Conditions may increase water demand; monitor soil moisture. |
| 5 | Anything else | Normal | Monitor soil moisture before irrigation. |

**Optional crop:** if one of the 22 dataset crops is given, the rainfall is compared with that crop's average rainfall in the dataset (for example, rice 236 mm, maize 85 mm). This is a fact about the dataset, not an agronomic requirement.

The response lists `rules_applied`, so the reason for every piece of advice is visible.

**Limitations:** the rainfall scale is that of the crop recommendation dataset (the dataset does not state the exact period it covers); there is no soil type, slope, crop stage or soil moisture input; thresholds are statistical, not field-calibrated.

## 9. Input validation

| Check | How | Response |
|---|---|---|
| Missing field | Pydantic required field | 422 |
| Wrong type (text, true/false) | `strict=True` | 422 |
| NaN / Infinity | `allow_inf_nan=False` | 422 |
| Negative N, P, K, rainfall, fertilizer, pesticide | `ge=0` | 422 |
| pH outside 0–14, humidity outside 0–100 | `ge` / `le` | 422 |
| Area 0 or negative | `gt=0` | 422 |
| Unexpected field (e.g. `Production`) | `extra="forbid"` | 422 |
| Unsupported crop / state / season | checked against model columns | 400 |
| Input outside training range (crop model) | accepted, flagged in `out_of_training_range` | 200 |

Upper limits are generous physical limits, not the training range, so unusual but real values are not rejected.

## 10. Error handling

Every error has the same shape:

```json
{"success": false, "error": "Input validation failed.", "details": ["ph: Input should be less than or equal to 14"]}
```

| Code | When |
|---|---|
| 400 | Unsupported crop, state or season |
| 422 | Missing / invalid input |
| 503 | The required model file was not loaded |
| 500 | Unexpected error; the client sees a generic message, details go only to the server console |

No stack traces or file paths are sent to the client.

## 11. Confusion matrix

The confusion matrix already existed from earlier work; in Phase 4 it was **verified and the script was rewritten** for clarity:

- uses the held-out test set (440 rows) and the saved Random Forest Classifier;
- uses scikit-learn's `confusion_matrix()` and `ConfusionMatrixDisplay`;
- all 22 classes in the model's fixed order; X-axis "Predicted Crop", Y-axis "Actual Crop", counts in every cell;
- **438 correct, 2 misclassified** (blackgram → maize, rice → jute), accuracy 99.55%;
- regenerated values are identical to the earlier CSV.

While verifying, the N, P, K values quoted for the two misclassified records in the old explanation turned out to be wrong; `docs/confusion_matrix_explanation.md` was rewritten with the correct values read from the test file.

Files: `src/generate_confusion_matrix.py` (commented code), `docs/figures/confusion_matrix_crop_recommendation.png`, `docs/figures/confusion_matrix_data.csv`, `docs/confusion_matrix_explanation.md` (full interpretation: rows/columns, diagonal, TP/FP/FN/TN for rice).

A confusion matrix is **not** used for yield prediction, which is regression and is evaluated with MAE, RMSE and R².

## 12. API examples

### `GET /health`
```json
{"status": "healthy",
 "models_loaded": {"crop_recommendation": true, "crop_yield_rf": true, "crop_yield_xgboost": true, "metadata": true},
 "selected_yield_model": "Random Forest Regressor"}
```

### `POST /api/crop-recommendation`
Request:
```json
{"N": 90, "P": 42, "K": 43, "temperature": 25.5, "humidity": 80, "ph": 6.5, "rainfall": 200}
```
Response (real output of the saved model):
```json
{"success": true, "recommended_crop": "rice", "model_confidence": 0.53,
 "message": "The model recommends rice for the provided agricultural conditions (model confidence 53%).",
 "out_of_training_range": [], "model_used": "Random Forest Classifier"}
```

### `POST /api/yield-prediction`
Request:
```json
{"crop": "Rice", "state": "Assam", "season": "Kharif", "area": 1000,
 "annual_rainfall": 2050, "fertilizer": 150000, "pesticide": 300}
```
Response (real output of the saved model):
```json
{"success": true, "predicted_yield": 2.195, "unit": "tonnes per hectare",
 "model_used": "Random Forest Regressor", "crop": "Rice", "state": "Assam", "season": "Kharif",
 "is_hilly_region": true, "fertilizer_per_ha": 150.0, "pesticide_per_ha": 0.3,
 "message": "Predicted yield for Rice in Assam (Kharif season) is 2.19 tonnes per hectare, based on historical data from 1997-2015."}
```

Unsupported category (HTTP 400):
```json
{"success": false, "error": "Unsupported crop 'Coconut'.", "details": ["Supported crop values: Arecanut, Arhar/Tur, ..."]}
```

### `POST /api/irrigation-guidance`
Request:
```json
{"rainfall": 45, "temperature": 31, "humidity": 50, "crop": "maize"}
```
Response:
```json
{"success": true,
 "irrigation_advice": "Irrigation may be required. Low rainfall together with high temperature and low humidity may increase water demand. Check soil moisture first. In our dataset, maize records have an average rainfall of 84.8 mm; the current rainfall is below that, so watch this crop's soil moisture closely.",
 "water_demand_level": "Higher",
 "rules_applied": ["Rainfall 45 mm is low (below 65 mm).", "Temperature 31 °C is high (29 °C or more).",
                   "Humidity 50% is low (below 60%).", "Compared with the dataset average rainfall for maize (84.8 mm)."],
 "factors_considered": ["Rainfall", "Temperature", "Humidity", "Crop"],
 "note": "This is indicative guidance based on available environmental information, not a precise irrigation schedule or water quantity. Always check soil moisture in the field."}
```

## 13. Testing results

`tests/test_phase4_backend.py` (17 tests, all using the real saved models):

| Requirement | Test(s) | Result |
|---|---|---|
| App starts | `test_app_starts` | Pass |
| Root endpoint | `test_root_endpoint` | Pass |
| Health endpoint | `test_health_endpoint` | Pass |
| All models load | `test_all_models_load` | Pass |
| Valid crop returned | `test_crop_recommendation_returns_valid_crop`, `..._matches_model_on_test_rows` | Pass |
| Finite yield, correct unit, `expm1` applied | `test_yield_prediction_finite_and_unit`, `test_yield_prediction_is_inverse_transformed` | Pass |
| Irrigation advisory | `test_irrigation_guidance_valid`, `test_irrigation_thresholds_come_from_dataset` | Pass |
| Missing fields rejected | `test_missing_fields_rejected` | Pass |
| Invalid numbers rejected (incl. NaN, area ≤ 0, `Production`) | `test_invalid_numbers_rejected` | Pass |
| Unsupported categories handled | `test_unsupported_categories_rejected`, `test_category_matching_ignores_case` | Pass |
| Feature order matches models | `test_feature_order_matches_models` | Pass |
| Confusion matrix has 22 classes | `test_confusion_matrix_has_22_classes` | Pass |
| Confusion matrix from test data, figure exists | `test_confusion_matrix_uses_test_data` | Pass |

Regression tests: Phase 3 6/6 pass, Phase 2 8/8 pass, Phase 1 4/5 pass. The one Phase 1 failure is `test_project_structure`, which looks for a `.gitignore` file; that file was not present in the copy of the project used for this phase (it should exist in the original project folder).

## 14. Limitations

- Predictions only reflect the public datasets. The yield model learned from 1997–2015 state-level data and cannot know about new varieties, local soil or farm practice.
- The yield model works at state level; it cannot distinguish two farms in the same state with the same inputs.
- Accuracy is much better for the 11 hilly states (R² 0.945) than for all of India (R² 0.637); the API says when a state is outside the hilly set.
- The crop recommendation dataset is balanced and fairly "clean", so the 99.55% test accuracy may be higher than real-field performance.
- Irrigation guidance is indicative only (see section 8).
- No authentication, database or deployment (outside Phase 4 scope).

## 15. Running the backend

From the project root (the folder that contains `backend/` and `models/`):

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open:
- http://127.0.0.1:8000/docs (interactive documentation, try every endpoint with "Try it out")
- http://127.0.0.1:8000/health (model status)

Run the tests:

```bash
python -m pytest tests -v
# or one file without pytest:
python tests/test_phase4_backend.py
```

Regenerate the confusion matrix:

```bash
python src/generate_confusion_matrix.py
```
