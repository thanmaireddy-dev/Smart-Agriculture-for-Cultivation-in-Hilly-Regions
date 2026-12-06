"""
Phase 4 Tests: Backend API & Confusion Matrix
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions

Run from the project root, either way:
    python -m pytest tests/test_phase4_backend.py -v
    python tests/test_phase4_backend.py

All prediction tests use the REAL saved models (no mocked predictions).
"""

import math
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")  # scikit-learn version notices while unpickling

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend import model_loader
from backend.main import app
from backend.services import irrigation_guidance

client = TestClient(app)

VALID_CROP_INPUT = {"N": 90, "P": 42, "K": 43, "temperature": 25.5, "humidity": 80, "ph": 6.5, "rainfall": 200}
VALID_YIELD_INPUT = {"crop": "Rice", "state": "Assam", "season": "Kharif", "area": 1000,
                     "annual_rainfall": 2050, "fertilizer": 150000, "pesticide": 300}

FIGURES = PROJECT_ROOT / "docs" / "figures"
CM_CSV = FIGURES / "confusion_matrix_data.csv"
CM_PNG = FIGURES / "confusion_matrix_crop_recommendation.png"


# 1. Application starts (startup event loads the models)
def test_app_starts():
    with TestClient(app) as started_client:
        assert started_client.get("/").status_code == 200


# 2. Root endpoint
def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    endpoints = response.json()["endpoints"]
    for path in ["/api/crop-recommendation", "/api/yield-prediction", "/api/irrigation-guidance", "/health"]:
        assert any(path in value for value in endpoints.values())


# 3. Health endpoint
def test_health_endpoint():
    data = client.get("/health").json()
    assert data["status"] == "healthy"
    assert data["selected_yield_model"] == "Random Forest Regressor"


# 4. All models load
def test_all_models_load():
    status = model_loader.load_all_models()
    assert status == {"crop_recommendation": True, "crop_yield_rf": True,
                      "crop_yield_xgboost": True, "metadata": True}


# 5. Crop recommendation returns a valid crop
def test_crop_recommendation_returns_valid_crop():
    response = client.post("/api/crop-recommendation", json=VALID_CROP_INPUT)
    assert response.status_code == 200
    data = response.json()
    classes = model_loader.get_model_artifact("crop_recommendation")["model"].classes_
    assert data["success"] is True
    assert data["recommended_crop"] in classes
    assert 0 < data["model_confidence"] <= 1


def test_crop_recommendation_matches_model_on_test_rows():
    """The API must give the same answer as calling the model directly."""
    model = model_loader.get_model_artifact("crop_recommendation")["model"]
    test_rows = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crop_recommendation_test.csv").head(10)
    for _, row in test_rows.iterrows():
        features = {name: float(row[name]) for name in VALID_CROP_INPUT}
        api_crop = client.post("/api/crop-recommendation", json=features).json()["recommended_crop"]
        assert api_crop == model.predict(pd.DataFrame([features]))[0]


# 6 + 7. Yield prediction is finite and in tonnes per hectare
def test_yield_prediction_finite_and_unit():
    response = client.post("/api/yield-prediction", json=VALID_YIELD_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert math.isfinite(data["predicted_yield"]) and data["predicted_yield"] >= 0
    assert data["unit"] == "tonnes per hectare"
    assert data["model_used"] == "Random Forest Regressor"
    assert data["is_hilly_region"] is True
    assert data["fertilizer_per_ha"] == 150.0  # 150000 kg / 1000 ha


def test_yield_prediction_is_inverse_transformed():
    """API value must equal expm1(model output) for a real held-out test record, and be near the real yield scale."""
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crop_yield_hilly_test.csv")
    encoded = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crop_yield_test_encoded.csv")
    artifact, _ = model_loader.get_selected_yield_model()
    record = test_df.iloc[0]
    payload = {"crop": record["Crop"], "state": record["State"], "season": record["Season"],
               "area": float(record["Area"]), "annual_rainfall": float(record["Annual_Rainfall"]),
               "fertilizer": float(record["Fertilizer"]), "pesticide": float(record["Pesticide"])}
    api_value = client.post("/api/yield-prediction", json=payload).json()["predicted_yield"]

    # Find the same record in the Phase 2 encoded test file and predict directly.
    match = encoded[(encoded["Area"] == record["Area"]) & (encoded["Fertilizer"] == record["Fertilizer"])
                    & (encoded[f"Crop_{record['Crop']}"] == 1) & (encoded[f"State_{record['State']}"] == 1)]
    direct = float(np.expm1(artifact["model"].predict(match[artifact["feature_names"]].head(1))[0]))
    assert abs(api_value - direct) < 1e-3


# 8. Irrigation guidance returns a valid advisory
def test_irrigation_guidance_valid():
    dry_hot = client.post("/api/irrigation-guidance", json={"rainfall": 30, "temperature": 33, "humidity": 40}).json()
    assert dry_hot["water_demand_level"] == "Higher"
    assert "may be required" in dry_hot["irrigation_advice"]

    wet = client.post("/api/irrigation-guidance", json={"rainfall": 200, "temperature": 22, "humidity": 85}).json()
    assert wet["water_demand_level"] == "Lower"
    assert "reduced" in wet["irrigation_advice"]

    with_crop = client.post("/api/irrigation-guidance",
                            json={"rainfall": 100, "temperature": 25, "humidity": 70, "crop": "Rice"}).json()
    assert "Crop" in with_crop["factors_considered"]
    assert "indicative" in with_crop["note"]


def test_irrigation_thresholds_come_from_dataset():
    """The documented thresholds are the rounded dataset quartiles."""
    data = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "crop_recommendation.csv")
    assert round(data["rainfall"].quantile(0.25)) == irrigation_guidance.LOW_RAINFALL_MM
    assert abs(data["rainfall"].quantile(0.75) - irrigation_guidance.HIGH_RAINFALL_MM) < 1
    assert round(data["temperature"].quantile(0.75)) == irrigation_guidance.HIGH_TEMPERATURE_C
    assert round(data["humidity"].quantile(0.25)) == irrigation_guidance.LOW_HUMIDITY_PERCENT


# 9. Missing fields are rejected
def test_missing_fields_rejected():
    incomplete = dict(VALID_CROP_INPUT)
    del incomplete["ph"]
    response = client.post("/api/crop-recommendation", json=incomplete)
    assert response.status_code == 422
    assert response.json()["success"] is False
    assert any("ph" in detail for detail in response.json()["details"])

    response = client.post("/api/yield-prediction", json={"crop": "Rice"})
    assert response.status_code == 422


# 10. Invalid numbers are rejected
def test_invalid_numbers_rejected():
    bad_values = [("N", -5), ("ph", 15), ("humidity", 120), ("rainfall", "lots"), ("temperature", True)]
    for field, value in bad_values:
        response = client.post("/api/crop-recommendation", json={**VALID_CROP_INPUT, field: value})
        assert response.status_code == 422, f"{field}={value} should be rejected"

    for area in [0, -10]:
        response = client.post("/api/yield-prediction", json={**VALID_YIELD_INPUT, "area": area})
        assert response.status_code == 422

    # NaN / Infinity (Python's JSON allows them, so send raw text)
    raw = '{"N": NaN, "P": 42, "K": 43, "temperature": 25, "humidity": 80, "ph": 6.5, "rainfall": 200}'
    response = client.post("/api/crop-recommendation", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422

    # Production must never be accepted (target leakage)
    response = client.post("/api/yield-prediction", json={**VALID_YIELD_INPUT, "Production": 5000})
    assert response.status_code == 422


# 11. Unsupported categories are handled safely
def test_unsupported_categories_rejected():
    for field, value in [("crop", "Coconut"), ("crop", "Dragonfruit"), ("state", "Atlantis"), ("season", "Monsoon")]:
        response = client.post("/api/yield-prediction", json={**VALID_YIELD_INPUT, field: value})
        assert response.status_code == 400
        body = response.json()
        assert body["success"] is False and "Unsupported" in body["error"]
        assert "Traceback" not in response.text and "models/" not in response.text

    response = client.post("/api/irrigation-guidance",
                           json={"rainfall": 50, "temperature": 25, "humidity": 60, "crop": "Wheat"})
    assert response.status_code == 400


def test_category_matching_ignores_case():
    response = client.post("/api/yield-prediction",
                           json={**VALID_YIELD_INPUT, "crop": "rice", "state": "ASSAM", "season": " kharif "})
    assert response.status_code == 200
    assert response.json()["crop"] == "Rice"


# 12. Feature order matches the trained models
def test_feature_order_matches_models():
    rec = model_loader.get_model_artifact("crop_recommendation")
    assert rec["feature_names"] == ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    assert list(rec["model"].feature_names_in_) == rec["feature_names"]

    rf = model_loader.get_model_artifact("crop_yield_rf")
    xgb = model_loader.get_model_artifact("crop_yield_xgboost")
    assert list(rf["model"].feature_names_in_) == rf["feature_names"]
    assert xgb["model"].get_booster().feature_names == xgb["feature_names"]
    assert rf["feature_names"][:6] == ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide",
                                       "Fertilizer_per_ha", "Pesticide_per_ha"]
    assert "Production" not in rf["feature_names"] and "Crop_Year" not in rf["feature_names"]


# 13. Confusion matrix contains all 22 crop classes
def test_confusion_matrix_has_22_classes():
    matrix = pd.read_csv(CM_CSV, index_col=0)
    classes = list(model_loader.get_model_artifact("crop_recommendation")["model"].classes_)
    assert matrix.shape == (22, 22)
    assert list(matrix.index) == classes and list(matrix.columns) == classes


# 14. Confusion matrix figure exists and the matrix comes from held-out TEST data
def test_confusion_matrix_uses_test_data():
    assert CM_PNG.exists() and CM_PNG.stat().st_size > 10_000

    from sklearn.metrics import confusion_matrix
    artifact = joblib.load(PROJECT_ROOT / "models" / "crop_recommendation_rf.joblib")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crop_recommendation_test.csv")
    predictions = artifact["model"].predict(test_df[artifact["feature_names"]])
    expected = confusion_matrix(test_df["label"], predictions, labels=artifact["model"].classes_)

    saved = pd.read_csv(CM_CSV, index_col=0).values
    assert (saved == expected).all()
    assert saved.sum() == len(test_df) == 440       # every test row counted once
    assert np.trace(saved) == 438                   # matches the reported 99.55% accuracy


if __name__ == "__main__":
    tests = [(name, func) for name, func in list(globals().items()) if name.startswith("test_") and callable(func)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"[PASS] {name}")
        except Exception as error:
            failed += 1
            print(f"[FAIL] {name}: {error}")
    print(f"\n{len(tests) - failed}/{len(tests)} Phase 4 tests passed.")
    sys.exit(1 if failed else 0)
