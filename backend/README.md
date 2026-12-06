# Backend (Phase 4): FastAPI

Connects the trained models to the Phase 5 frontend. Full explanation: [docs/phase4_backend_development.md](../docs/phase4_backend_development.md).

## Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app, endpoints, error handlers, loads models at startup |
| `schemas.py` | Pydantic request/response models (all input validation) |
| `model_loader.py` | Loads the 3 models once, checks feature order, `SELECTED_YIELD_MODEL` setting |
| `services/crop_recommendation.py` | Random Forest Classifier prediction |
| `services/yield_prediction.py` | One-hot encoding, per-hectare features, Random Forest Regressor, `expm1()` |
| `services/irrigation_guidance.py` | Rule-based irrigation advice (dataset-derived thresholds) |

## Endpoints

| Method | Endpoint | Body |
|---|---|---|
| GET | `/` | none |
| GET | `/health` | none |
| POST | `/api/crop-recommendation` | `N, P, K, temperature, humidity, ph, rainfall` |
| POST | `/api/yield-prediction` | `crop, state, season, area, annual_rainfall, fertilizer, pesticide` |
| POST | `/api/irrigation-guidance` | `rainfall, temperature, humidity`, optional `crop` |

## Run (from the project root)

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000/docs to try every endpoint.

Tests: `python -m pytest tests/test_phase4_backend.py -v`
