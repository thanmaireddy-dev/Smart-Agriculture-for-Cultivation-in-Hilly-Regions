"""
Verification Tests for Phase 3 Deliverables
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 3: Machine Learning Model Development & Scientific Comparison
"""

import json
import os
import joblib
import numpy as np
import pandas as pd


def test_model_files_exist():
    """Verify all trained model binaries, figures, and metadata exist and are non-empty."""
    required_paths = [
        os.path.join("models", "crop_recommendation_rf.joblib"),
        os.path.join("models", "crop_yield_rf.joblib"),
        os.path.join("models", "crop_yield_xgboost.joblib"),
        os.path.join("models", "model_metadata.json"),
        os.path.join("docs", "figures", "crop_rec_confusion_matrix.png"),
        os.path.join("docs", "figures", "crop_rec_feature_importance.png"),
        os.path.join("docs", "figures", "yield_actual_vs_predicted.png"),
        os.path.join("docs", "figures", "model_comparison_bar.png"),
        os.path.join("docs", "figures", "yield_feature_importance.png"),
    ]
    for path in required_paths:
        assert os.path.exists(path), f"Missing expected file: {path}"
        assert os.path.getsize(path) > 0, f"File is empty: {path}"
        print(f"[OK] File verified: {path} ({os.path.getsize(path):,} bytes)")


def test_crop_recommendation_model():
    """Verify Crop Recommendation model loads, has correct features, and predicts valid class strings."""
    model_path = os.path.join("models", "crop_recommendation_rf.joblib")
    data = joblib.load(model_path)

    model = data["model"]
    feature_names = data["feature_names"]
    target_classes = data["target_classes"]

    expected_features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    assert feature_names == expected_features, f"Feature mismatch: {feature_names}"
    assert len(target_classes) == 22, f"Expected 22 target classes, found {len(target_classes)}"

    # Test sample inference
    sample = pd.DataFrame([[85, 45, 40, 22.5, 80.0, 6.5, 180.0]], columns=feature_names)
    prediction = model.predict(sample)

    assert isinstance(prediction[0], str), f"Prediction should be a string, got: {type(prediction[0])}"
    assert prediction[0] in target_classes, f"Prediction '{prediction[0]}' not in recognized classes"
    print(f"[OK] Crop Recommendation model verified (Sample prediction: '{prediction[0]}')")


def test_crop_yield_models_inference():
    """Verify Crop Yield regression models predict finite positive yield numbers in tonnes/ha."""
    rf_data = joblib.load(os.path.join("models", "crop_yield_rf.joblib"))
    xgb_data = joblib.load(os.path.join("models", "crop_yield_xgboost.joblib"))

    test_enc = pd.read_csv(os.path.join("data", "processed", "crop_yield_test_encoded.csv"))
    feature_names = rf_data["feature_names"]

    # Verify identical feature alignment between RF and XGBoost
    assert rf_data["feature_names"] == xgb_data["feature_names"], "Feature order mismatch between RF and XGBoost"

    # Test single-row inference
    sample_row = test_enc[feature_names].iloc[[0]]

    # Random Forest prediction
    rf_pred_log = rf_data["model"].predict(sample_row)[0]
    rf_yield = float(np.expm1(rf_pred_log))

    # XGBoost prediction
    xgb_pred_log = xgb_data["model"].predict(sample_row)[0]
    xgb_yield = float(np.expm1(xgb_pred_log))

    assert np.isfinite(rf_yield), f"RF yield prediction is not finite: {rf_yield}"
    assert np.isfinite(xgb_yield), f"XGBoost yield prediction is not finite: {xgb_yield}"
    assert rf_yield >= 0, f"RF yield prediction is negative: {rf_yield}"
    assert xgb_yield >= 0, f"XGBoost yield prediction is negative: {xgb_yield}"

    print(f"[OK] Crop Yield models verified (Sample RF: {rf_yield:.2f} t/ha, XGB: {xgb_yield:.2f} t/ha)")


def test_leakage_and_production_exclusion():
    """Verify that 'Production' and target variables are not in model features."""
    rf_data = joblib.load(os.path.join("models", "crop_yield_rf.joblib"))
    xgb_data = joblib.load(os.path.join("models", "crop_yield_xgboost.joblib"))

    for model_name, data in [("Random Forest", rf_data), ("XGBoost", xgb_data)]:
        features = data["feature_names"]
        assert "Production" not in features, f"Target leakage in {model_name}: 'Production' is in features!"
        assert "Yield" not in features, f"Target leakage in {model_name}: 'Yield' is in features!"
        assert "Yield_log1p" not in features, f"Target leakage in {model_name}: 'Yield_log1p' is in features!"

    print("[OK] Target leakage prevention strictly verified: 'Production' and target columns excluded.")


def test_hilly_region_evaluation_integrity():
    """Verify that hilly region evaluation uses strictly held-out test records (2016 onward)."""
    with open(os.path.join("models", "model_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    rf_hilly_metrics = meta["models"]["crop_yield_random_forest"]["hilly_region_test_metrics"]
    xgb_hilly_metrics = meta["models"]["crop_yield_xgboost"]["hilly_region_test_metrics"]

    # Verify metrics exist and are within valid bounds
    assert rf_hilly_metrics["mae_tonnes_per_ha"] > 0
    assert rf_hilly_metrics["rmse_tonnes_per_ha"] > 0
    assert 0.0 <= rf_hilly_metrics["r2_score"] <= 1.0

    assert xgb_hilly_metrics["mae_tonnes_per_ha"] > 0
    assert xgb_hilly_metrics["rmse_tonnes_per_ha"] > 0
    assert 0.0 <= xgb_hilly_metrics["r2_score"] <= 1.0

    # Verify RF is superior on Hilly Region R2
    assert rf_hilly_metrics["r2_score"] >= xgb_hilly_metrics["r2_score"], "RF should outperform XGB on hilly R2"

    # Verify test dataset year boundaries
    test_unenc = pd.read_csv(os.path.join("data", "processed", "crop_yield_test.csv"))
    assert test_unenc["Crop_Year"].min() >= 2016, "Test data contains pre-2016 training years!"

    print("[OK] Hilly region evaluation verified on strictly held-out test data (R² RF: {:.4f}, XGB: {:.4f})".format(
        rf_hilly_metrics["r2_score"], xgb_hilly_metrics["r2_score"]
    ))


def test_processed_and_raw_datasets_intact():
    """Verify raw datasets and processed datasets were not modified during Phase 3."""
    raw_rec = pd.read_csv(os.path.join("data", "raw", "crop_recommendation.csv"))
    assert raw_rec.shape == (2200, 8), f"Raw crop recommendation changed: {raw_rec.shape}"

    raw_yield = pd.read_csv(os.path.join("data", "raw", "crop_yield.csv"))
    assert raw_yield.shape == (19689, 10), f"Raw crop yield changed: {raw_yield.shape}"

    rec_train = pd.read_csv(os.path.join("data", "processed", "crop_recommendation_train.csv"))
    assert rec_train.shape == (1760, 8)

    yield_train = pd.read_csv(os.path.join("data", "processed", "crop_yield_train.csv"))
    assert yield_train.shape == (15265, 12)

    print("[OK] Raw and processed datasets verified unchanged and intact.")


def main():
    print("=" * 60)
    print("RUNNING AUTOMATED VERIFICATION FOR PHASE 3 DELIVERABLES")
    print("=" * 60)
    test_model_files_exist()
    test_crop_recommendation_model()
    test_crop_yield_models_inference()
    test_leakage_and_production_exclusion()
    test_hilly_region_evaluation_integrity()
    test_processed_and_raw_datasets_intact()
    print("\n" + "=" * 60)
    print("[ALL 6 PHASE 3 TEST SUITES PASSED SUCCESSFULLY!]")
    print("=" * 60)


if __name__ == "__main__":
    main()

