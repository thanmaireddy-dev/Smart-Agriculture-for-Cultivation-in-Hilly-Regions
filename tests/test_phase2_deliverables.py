"""
Verification Tests for Phase 2 Deliverables
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 2: Data Preprocessing, Feature Engineering & Cleaning
"""

import os
import json
import pandas as pd
import numpy as np


def test_processed_files_exist():
    """Verify all expected Phase 2 processed CSV files and metadata exist and are non-empty."""
    expected_files = [
        os.path.join("data", "processed", "crop_recommendation_clean.csv"),
        os.path.join("data", "processed", "crop_recommendation_train.csv"),
        os.path.join("data", "processed", "crop_recommendation_test.csv"),
        os.path.join("data", "processed", "crop_yield_clean.csv"),
        os.path.join("data", "processed", "crop_yield_coconut.csv"),
        os.path.join("data", "processed", "crop_yield_hilly_regions.csv"),
        os.path.join("data", "processed", "crop_yield_train.csv"),
        os.path.join("data", "processed", "crop_yield_test.csv"),
        os.path.join("data", "processed", "crop_yield_train_encoded.csv"),
        os.path.join("data", "processed", "crop_yield_test_encoded.csv"),
        os.path.join("data", "processed", "crop_yield_hilly_train.csv"),
        os.path.join("data", "processed", "crop_yield_hilly_test.csv"),
        os.path.join("data", "processed", "feature_metadata.json"),
    ]
    for file_path in expected_files:
        assert os.path.exists(file_path), f"Missing expected processed file: {file_path}"
        assert os.path.getsize(file_path) > 0, f"File is empty: {file_path}"
        print(f"[OK] Processed file verified: {file_path} ({os.path.getsize(file_path):,} bytes)")


def test_raw_datasets_unchanged():
    """Verify raw datasets remain strictly untouched and immutable."""
    raw_rec = pd.read_csv(os.path.join("data", "raw", "crop_recommendation.csv"))
    assert raw_rec.shape == (2200, 8), f"Raw crop recommendation modified: {raw_rec.shape}"

    raw_yield = pd.read_csv(os.path.join("data", "raw", "crop_yield.csv"))
    assert raw_yield.shape == (19689, 10), f"Raw crop yield modified: {raw_yield.shape}"
    print("[OK] Raw datasets verified immutable and unchanged.")


def test_crop_recommendation_splits():
    """Verify Crop Recommendation train/test split shapes, stratification, and features."""
    train_path = os.path.join("data", "processed", "crop_recommendation_train.csv")
    test_path = os.path.join("data", "processed", "crop_recommendation_test.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Check shapes (80/20 of 2200 = 1760 and 440)
    assert train_df.shape == (1760, 8), f"Unexpected train shape: {train_df.shape}"
    assert test_df.shape == (440, 8), f"Unexpected test shape: {test_df.shape}"

    # Check nulls
    assert train_df.isnull().sum().sum() == 0, "Train set contains missing values."
    assert test_df.isnull().sum().sum() == 0, "Test set contains missing values."

    # Check negative values in numerical features
    numeric_features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    assert (train_df[numeric_features] < 0).sum().sum() == 0, "Negative values in train features."
    assert (test_df[numeric_features] < 0).sum().sum() == 0, "Negative values in test features."

    # Check stratification: exactly 80 train and 20 test per crop class
    assert train_df["label"].nunique() == 22, "Train set missing crop classes."
    assert test_df["label"].nunique() == 22, "Test set missing crop classes."
    assert (train_df["label"].value_counts() == 80).all(), "Class imbalance in train set."
    assert (test_df["label"].value_counts() == 20).all(), "Class imbalance in test set."

    print("[OK] Crop recommendation stratified splits verified successfully.")


def test_crop_yield_leakage_prevention():
    """Verify that 'Production' is strictly excluded from model training datasets to prevent target leakage."""
    train_path = os.path.join("data", "processed", "crop_yield_train.csv")
    test_path = os.path.join("data", "processed", "crop_yield_test.csv")
    train_enc_path = os.path.join("data", "processed", "crop_yield_train_encoded.csv")
    test_enc_path = os.path.join("data", "processed", "crop_yield_test_encoded.csv")

    for path in [train_path, test_path, train_enc_path, test_enc_path]:
        df = pd.read_csv(path)
        assert "Production" not in df.columns, f"CRITICAL LEAKAGE DETECTED: 'Production' found in {path}"

    # Check metadata explicitly documents this
    meta_path = os.path.join("data", "processed", "feature_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert "Production" in meta.get("excluded_features", []), "Production not listed in excluded features metadata."

    print("[OK] Target leakage prevention verified: 'Production' completely omitted from training features.")


def test_crop_yield_unit_consistency():
    """Verify that count-based Coconut records are isolated from weight-based crop yield datasets."""
    clean_yield_path = os.path.join("data", "processed", "crop_yield_clean.csv")
    coconut_path = os.path.join("data", "processed", "crop_yield_coconut.csv")

    clean_df = pd.read_csv(clean_yield_path)
    coco_df = pd.read_csv(coconut_path)

    # Coconut must be isolated
    assert "Coconut" not in clean_df["Crop"].unique(), "Coconut still present in weight-based crop yield dataset."
    assert (coco_df["Crop"] == "Coconut").all(), "Non-coconut crops found in coconut dataset."
    assert len(coco_df) == 172, f"Expected 172 Coconut records, found: {len(coco_df)}"
    assert len(clean_df) == 19517, f"Expected 19,517 weight-based records, found: {len(clean_df)}"

    print("[OK] Crop yield unit consistency verified: Coconut safely isolated (172 records).")


def test_feature_engineering_integrity():
    """Verify that per-hectare ratios and log1p transformations are correctly computed without division by zero."""
    clean_yield_path = os.path.join("data", "processed", "crop_yield_clean.csv")
    df = pd.read_csv(clean_yield_path)

    # Check column existence
    assert "Fertilizer_per_ha" in df.columns, "Fertilizer_per_ha missing from cleaned yield data."
    assert "Pesticide_per_ha" in df.columns, "Pesticide_per_ha missing from cleaned yield data."
    assert "Yield_log1p" in df.columns, "Yield_log1p missing from cleaned yield data."

    # Check no infinities or NaNs from division
    assert not np.isinf(df["Fertilizer_per_ha"]).any(), "Infinite values in Fertilizer_per_ha."
    assert not np.isinf(df["Pesticide_per_ha"]).any(), "Infinite values in Pesticide_per_ha."
    assert not np.isnan(df["Fertilizer_per_ha"]).any(), "NaN values in Fertilizer_per_ha."
    assert not np.isnan(df["Pesticide_per_ha"]).any(), "NaN values in Pesticide_per_ha."

    # Check formula correctness on sample rows
    calc_fert = df["Fertilizer"] / df["Area"]
    calc_pest = df["Pesticide"] / df["Area"]
    calc_log = np.log1p(df["Yield"])

    assert np.allclose(df["Fertilizer_per_ha"], calc_fert), "Fertilizer_per_ha calculation mismatch."
    assert np.allclose(df["Pesticide_per_ha"], calc_pest), "Pesticide_per_ha calculation mismatch."
    assert np.allclose(df["Yield_log1p"], calc_log), "Yield_log1p calculation mismatch."

    # Verify inverse transform recovers original yield
    recovered_yield = np.expm1(df["Yield_log1p"])
    assert np.allclose(df["Yield"], recovered_yield, atol=1e-5), "Inverse transform failed to recover Yield."

    print("[OK] Feature engineering math and inverse transformation verified successfully.")


def test_chronological_splits_and_encoding():
    """Verify chronological split boundaries (<=2015 vs >=2016) and categorical encoding consistency."""
    train_df = pd.read_csv(os.path.join("data", "processed", "crop_yield_train.csv"))
    test_df = pd.read_csv(os.path.join("data", "processed", "crop_yield_test.csv"))
    train_enc = pd.read_csv(os.path.join("data", "processed", "crop_yield_train_encoded.csv"))
    test_enc = pd.read_csv(os.path.join("data", "processed", "crop_yield_test_encoded.csv"))

    # Verify chronological separation
    assert train_df["Crop_Year"].max() <= 2015, f"Train set contains future years: max={train_df['Crop_Year'].max()}"
    assert test_df["Crop_Year"].min() >= 2016, f"Test set contains past years: min={test_df['Crop_Year'].min()}"

    # Verify row counts
    assert len(train_df) == 15265, f"Expected 15,265 train rows, found: {len(train_df)}"
    assert len(test_df) == 4252, f"Expected 4,252 test rows, found: {len(test_df)}"
    assert len(train_df) + len(test_df) == 19517, "Total split rows do not sum to clean dataset rows."

    # Verify encoded datasets have identical columns and alignment
    assert list(train_enc.columns) == list(test_enc.columns), "Column mismatch between train and test encoded datasets."
    assert len(train_enc) == 15265, f"Unexpected encoded train rows: {len(train_enc)}"
    assert len(test_enc) == 4252, f"Unexpected encoded test rows: {len(test_enc)}"
    assert train_enc.isnull().sum().sum() == 0, "Missing values in encoded train dataset."
    assert test_enc.isnull().sum().sum() == 0, "Missing values in encoded test dataset."

    print("[OK] Chronological splitting and categorical encoding verified successfully.")


def test_hilly_regions_representation():
    """Verify the 11 Indian hilly states representation in the dedicated hilly dataset and splits."""
    hilly_all = pd.read_csv(os.path.join("data", "processed", "crop_yield_hilly_regions.csv"))
    hilly_train = pd.read_csv(os.path.join("data", "processed", "crop_yield_hilly_train.csv"))
    hilly_test = pd.read_csv(os.path.join("data", "processed", "crop_yield_hilly_test.csv"))

    expected_hilly_states = {
        "Uttarakhand", "Assam", "Nagaland", "Meghalaya", "Jammu and Kashmir",
        "Himachal Pradesh", "Manipur", "Tripura", "Mizoram", "Arunachal Pradesh", "Sikkim"
    }

    assert set(hilly_all["State"].unique()) == expected_hilly_states, "Hilly states mismatch in full hilly dataset."
    assert len(hilly_all) == 5876, f"Expected 5,876 hilly records (excluding coconut), found: {len(hilly_all)}"
    assert len(hilly_train) == 4558, f"Expected 4,558 hilly train records, found: {len(hilly_train)}"
    assert len(hilly_test) == 1318, f"Expected 1,318 hilly test records, found: {len(hilly_test)}"
    assert len(hilly_train) + len(hilly_test) == len(hilly_all), "Hilly splits do not sum to total hilly records."

    print("[OK] Hilly region dataset and splits verified successfully across all 11 states.")


def main():
    print("=" * 60)
    print("RUNNING AUTOMATED VERIFICATION FOR PHASE 2 DELIVERABLES")
    print("=" * 60)
    test_processed_files_exist()
    test_raw_datasets_unchanged()
    test_crop_recommendation_splits()
    test_crop_yield_leakage_prevention()
    test_crop_yield_unit_consistency()
    test_feature_engineering_integrity()
    test_chronological_splits_and_encoding()
    test_hilly_regions_representation()
    print("\n" + "=" * 60)
    print("[ALL 8 PHASE 2 TEST SUITES PASSED SUCCESSFULLY!]")
    print("=" * 60)


if __name__ == "__main__":
    main()

