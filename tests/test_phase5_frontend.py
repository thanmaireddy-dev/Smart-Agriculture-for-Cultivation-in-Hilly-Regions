"""
Verification tests for Phase 5 (frontend and integration)
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions

These tests check that the React frontend stays CONSISTENT with the backend and the models:
  - the frontend files exist and the API address is configured in one place,
  - dropdown categories equal the categories the yield model was trained on,
  - every response field the pages read really exists in the backend schemas,
  - client-side validation limits equal the Pydantic limits,
  - the confusion matrix shown is the unchanged Phase 3/4 figure,
  - the reported metrics shown on Model Insights equal model_metadata.json,
  - the backend accepts browser requests from the frontend's origin (CORS).
The full browser workflow test is tests/e2e_browser_check.py (needs both servers running).
"""

import json
import re
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.schemas import (
    CropRecommendationRequest,
    CropRecommendationResponse,
    IrrigationGuidanceRequest,
    IrrigationGuidanceResponse,
    YieldPredictionRequest,
    YieldPredictionResponse,
)
from backend.services.yield_prediction import HILLY_STATES

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
SRC = FRONTEND / "src"
PAGES = SRC / "pages"


def read(path):
    return path.read_text(encoding="utf-8")


def test_frontend_structure():
    required = [
        "package.json", "vite.config.js", "index.html", ".env.example",
        "src/main.jsx", "src/App.jsx", "src/api.js", "src/config.js", "src/styles.css",
        "src/data/categories.json", "src/data/modelResults.js",
        "src/pages/HomePage.jsx", "src/pages/CropRecommendationPage.jsx", "src/pages/YieldPredictionPage.jsx",
        "src/pages/IrrigationPage.jsx", "src/pages/ModelInsightsPage.jsx", "src/pages/AboutPage.jsx",
        "src/components/Navbar.jsx", "src/components/Footer.jsx", "src/components/HealthStatus.jsx",
        "public/figures/confusion_matrix_crop_recommendation.png",
    ]
    for item in required:
        assert (FRONTEND / item).exists(), f"Missing frontend file: {item}"
    assert (ROOT / "docs" / "phase5_frontend_and_integration.md").exists()
    assert (ROOT / ".gitignore").exists()


def test_api_url_configured_in_one_place():
    assert "VITE_API_BASE_URL=http://127.0.0.1:8000" in read(FRONTEND / ".env.example")
    assert "import.meta.env.VITE_API_BASE_URL" in read(SRC / "config.js")
    for path in SRC.rglob("*.js*"):
        if path.name in ("config.js", "categories.json"):
            continue
        text = read(path)
        assert "127.0.0.1:8000" not in text and "localhost:8000" not in text, f"Hard-coded backend URL in {path.name}"
        if path.parent.name in ("pages", "components"):
            assert "fetch(" not in text, f"{path.name} must call the backend through api.js"


def test_api_layer_uses_real_endpoints():
    api = read(SRC / "api.js")
    for endpoint in ["/health", "/api/crop-recommendation", "/api/yield-prediction", "/api/irrigation-guidance"]:
        assert f"'{endpoint}'" in api, f"api.js does not call {endpoint}"
    assert "fetch(" in api
    # Each page sends its form to the backend through the matching api.js function.
    assert "usePrediction(recommendCrop)" in read(PAGES / "CropRecommendationPage.jsx")
    assert "usePrediction(predictYield)" in read(PAGES / "YieldPredictionPage.jsx")
    assert "usePrediction(getIrrigationGuidance)" in read(PAGES / "IrrigationPage.jsx")


def test_dropdown_categories_match_model():
    categories = json.loads(read(SRC / "data" / "categories.json"))
    metadata = json.loads(read(ROOT / "models" / "model_metadata.json"))
    columns = metadata["models"]["crop_yield_random_forest"]["feature_names"]

    def from_columns(prefix):
        return sorted(column[len(prefix):] for column in columns if column.startswith(prefix))

    assert sorted(categories["yieldCrops"]) == from_columns("Crop_")
    assert sorted(categories["yieldSeasons"]) == from_columns("Season_")
    assert sorted(categories["yieldStates"]) == from_columns("State_")
    assert sorted(categories["hillyStates"]) == sorted(HILLY_STATES)
    assert len(categories["hillyStates"]) == 11

    labels = pd.read_csv(ROOT / "data" / "processed" / "crop_recommendation_clean.csv")["label"].unique()
    assert sorted(categories["recommendationCrops"]) == sorted(labels)
    assert len(categories["recommendationCrops"]) == 22


def test_frontend_reads_only_real_response_fields():
    pairs = [
        ("CropRecommendationPage.jsx", CropRecommendationResponse),
        ("YieldPredictionPage.jsx", YieldPredictionResponse),
        ("IrrigationPage.jsx", IrrigationGuidanceResponse),
    ]
    for page, schema in pairs:
        used = set(re.findall(r"result\.([a-z_]+)", read(PAGES / page)))
        assert used, f"{page} does not display any response field"
        unknown = used - set(schema.model_fields)
        assert not unknown, f"{page} reads fields the backend does not return: {unknown}"


def test_client_validation_matches_backend_limits():
    pairs = [
        ("CropRecommendationPage.jsx", CropRecommendationRequest),
        ("YieldPredictionPage.jsx", YieldPredictionRequest),
        ("IrrigationPage.jsx", IrrigationGuidanceRequest),
    ]
    pattern = re.compile(r"name: '(\w+)'.*?rule: \{([^}]*)\}", re.S)
    for page, schema in pairs:
        properties = schema.model_json_schema()["properties"]
        fields = pattern.findall(read(PAGES / page))
        assert fields, f"No field rules found in {page}"
        for name, rule in fields:
            assert name in properties, f"{page}: '{name}' is not a backend input"
            backend = properties[name]
            for js_key, schema_key in [("min", "minimum"), ("max", "maximum"), ("minExclusive", "exclusiveMinimum")]:
                match = re.search(rf"\b{js_key}: (-?[\d.]+)", rule)
                frontend_value = float(match.group(1)) if match else None
                backend_value = backend.get(schema_key)
                assert frontend_value == (None if backend_value is None else float(backend_value)), \
                    f"{page} {name}: {js_key}={frontend_value} but backend {schema_key}={backend_value}"


def test_confusion_matrix_is_the_real_figure():
    original = ROOT / "docs" / "figures" / "confusion_matrix_crop_recommendation.png"
    shown = FRONTEND / "public" / "figures" / "confusion_matrix_crop_recommendation.png"
    assert shown.read_bytes() == original.read_bytes(), "Frontend confusion matrix differs from the Phase 3/4 figure"
    matrix = pd.read_csv(ROOT / "docs" / "figures" / "confusion_matrix_data.csv", index_col=0)
    assert matrix.shape == (22, 22)
    correct = int(sum(matrix.iloc[i, i] for i in range(22)))
    assert correct == 438 and int(matrix.values.sum()) == 440
    insights = read(SRC / "data" / "modelResults.js")
    assert "correctSamples: 438" in insights and "testSamples: 440" in insights


def test_displayed_metrics_match_metadata():
    metadata = json.loads(read(ROOT / "models" / "model_metadata.json"))["models"]
    results = read(SRC / "data" / "modelResults.js")
    crop = metadata["crop_recommendation"]
    for key, js in [("test_accuracy", "testAccuracy"), ("macro_precision", "macroPrecision"),
                    ("macro_recall", "macroRecall"), ("macro_f1", "macroF1")]:
        assert f"{js}: {crop[key]}" in results, f"{js} differs from model_metadata.json"

    rf, xgb = metadata["crop_yield_random_forest"], metadata["crop_yield_xgboost"]
    rows = re.findall(r"metric: '([^']+)', scope: '([^']+)', randomForest: ([\d.]+), xgboost: ([\d.]+)", results)
    assert len(rows) == 6
    key_of = {"MAE": "mae_tonnes_per_ha", "RMSE": "rmse_tonnes_per_ha", "R²": "r2_score"}
    for metric, scope, rf_value, xgb_value in rows:
        group = "hilly_region_test_metrics" if scope == "Hilly states" else "national_test_metrics"
        assert abs(float(rf_value) - rf[group][key_of[metric]]) < 0.0006, f"RF {scope} {metric}"
        assert abs(float(xgb_value) - xgb[group][key_of[metric]]) < 0.0006, f"XGBoost {scope} {metric}"


def test_backend_allows_frontend_origin():
    with TestClient(app) as client:
        preflight = client.options(
            "/api/crop-recommendation",
            headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "content-type"},
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") in ("*", "http://127.0.0.1:5173")

        # The exact sample request the crop page sends with "Use sample values".
        response = client.post("/api/crop-recommendation", headers={"Origin": "http://127.0.0.1:5173"},
                               json={"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 202.9})
        assert response.status_code == 200
        assert response.json()["recommended_crop"] == "rice"
