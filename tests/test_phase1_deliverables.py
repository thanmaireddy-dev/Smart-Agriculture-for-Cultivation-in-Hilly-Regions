"""
Verification test for Phase 1 Deliverables
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
"""

import os
import json
import pandas as pd


def test_project_structure():
    """Verify all core Phase 1 directories and files exist."""
    required_paths = [
        os.path.join("data", "raw", "crop_recommendation.csv"),
        os.path.join("data", "raw", "crop_yield.csv"),
        os.path.join("data", "processed"),
        os.path.join("notebooks", "01_dataset_exploration.ipynb"),
        os.path.join("src", "data_inspection.py"),
        os.path.join("src", "__init__.py"),
        os.path.join("docs", "dataset_analysis.md"),
        os.path.join("docs", "figures"),
        os.path.join("tests", "__init__.py"),
        "README.md",
        "requirements.txt",
        ".gitignore"
    ]
    for path in required_paths:
        assert os.path.exists(path), f"Missing expected path: {path}"
        print(f"[OK] Path exists: {path}")


def test_dataset_a_integrity():
    """Verify Crop Recommendation dataset shape, columns, and data quality."""
    path = os.path.join("data", "raw", "crop_recommendation.csv")
    df = pd.read_csv(path)
    assert df.shape == (2200, 8), f"Unexpected shape for Dataset A: {df.shape}"
    expected_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
    assert list(df.columns) == expected_cols, f"Column mismatch in Dataset A: {list(df.columns)}"
    assert df.isnull().sum().sum() == 0, "Dataset A contains unexpected null values"
    assert df.duplicated().sum() == 0, "Dataset A contains unexpected duplicate rows"
    assert df["label"].nunique() == 22, "Dataset A should contain exactly 22 unique crop classes"
    print("[OK] Dataset A (crop_recommendation.csv) verified successfully.")


def test_dataset_b_integrity():
    """Verify Crop Yield dataset shape, columns, and representation."""
    path = os.path.join("data", "raw", "crop_yield.csv")
    df = pd.read_csv(path)
    assert df.shape == (19689, 10), f"Unexpected shape for Dataset B: {df.shape}"
    expected_cols = ["Crop", "Crop_Year", "Season", "State", "Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"]
    assert list(df.columns) == expected_cols, f"Column mismatch in Dataset B: {list(df.columns)}"
    assert df.isnull().sum().sum() == 0, "Dataset B contains unexpected null values"
    assert df.duplicated().sum() == 0, "Dataset B contains unexpected duplicate rows"
    assert df["State"].nunique() == 30, "Dataset B should contain 30 Indian states/UTs"

    # Check hilly region representation
    hilly_states = [
        "Himachal Pradesh", "Uttarakhand", "Jammu and Kashmir",
        "Assam", "Meghalaya", "Sikkim", "Nagaland",
        "Manipur", "Mizoram", "Tripura", "Arunachal Pradesh"
    ]
    hilly_records = df[df["State"].isin(hilly_states)]
    assert len(hilly_records) == 5899, f"Expected 5,899 hilly region records, found {len(hilly_records)}"
    print("[OK] Dataset B (crop_yield.csv) verified successfully.")


def test_figures_exist():
    """Verify all 5 exploratory analysis figures exist and have non-trivial size."""
    figures = [
        "crop_rec_distribution.png",
        "crop_rec_correlations.png",
        "yield_distribution.png",
        "yield_vs_rainfall_fertilizer.png",
        "hilly_region_yield_breakdown.png"
    ]
    for fig in figures:
        fig_path = os.path.join("docs", "figures", fig)
        assert os.path.exists(fig_path), f"Missing figure file: {fig_path}"
        assert os.path.getsize(fig_path) > 10000, f"Figure file suspiciously small: {fig_path}"
        print(f"[OK] Figure verified: {fig} ({os.path.getsize(fig_path):,} bytes)")


def test_notebook_format():
    """Verify 01_dataset_exploration.ipynb is valid JSON and valid nbformat."""
    nb_path = os.path.join("notebooks", "01_dataset_exploration.ipynb")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb_data = json.load(f)
    assert nb_data.get("nbformat") == 4, "Notebook should be nbformat v4"
    assert len(nb_data.get("cells", [])) > 0, "Notebook should have cells"
    print(f"[OK] Notebook verified: {len(nb_data['cells'])} cells.")


def main():
    print("=" * 60)
    print("RUNNING AUTOMATED VERIFICATION FOR PHASE 1 DELIVERABLES")
    print("=" * 60)
    test_project_structure()
    test_dataset_a_integrity()
    test_dataset_b_integrity()
    test_figures_exist()
    test_notebook_format()
    print("\n[ALL 5 TEST SUITES PASSED SUCCESSFULLY!]")


if __name__ == "__main__":
    main()
