"""
Data Preparation & Pipeline Orchestration Module
Project: Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase: Phase 2 - Data Preprocessing, Feature Engineering & Cleaning

Responsibilities:
1. Coordinate the end-to-end data cleaning and feature engineering pipelines
2. Perform stratified 80/20 train/test split for Crop Recommendation (Dataset A)
3. Perform chronological 80/20 train/test split for Crop Yield Prediction (Dataset B)
4. Enforce strict Target Leakage Prevention by omitting 'Production' from all training sets
5. Perform leakage-free One-Hot Encoding on categorical features (fitted strictly on train split)
6. Export human-readable CSVs and encoded model-ready CSVs to data/processed/
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path so modules in src can be imported cleanly
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.data_cleaning import clean_crop_recommendation, clean_crop_yield
    from src.feature_engineering import (
        add_agronomic_features,
        encode_categorical_features,
        save_feature_metadata
    )
except ModuleNotFoundError:
    from data_cleaning import clean_crop_recommendation, clean_crop_yield
    from feature_engineering import (
        add_agronomic_features,
        encode_categorical_features,
        save_feature_metadata
    )


def prepare_crop_recommendation(
    clean_path: str = os.path.join("data", "processed", "crop_recommendation_clean.csv"),
    train_output_path: str = os.path.join("data", "processed", "crop_recommendation_train.csv"),
    test_output_path: str = os.path.join("data", "processed", "crop_recommendation_test.csv"),
    test_size: float = 0.20,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepares train/test splits for Crop Recommendation.
    
    Split Strategy:
    - 80% training data (1,760 rows) / 20% testing data (440 rows)
    - Stratified splitting on target 'label':
      Guarantees every one of the 22 crops has exactly 80 training and 20 testing samples.
    - Fixed random_state=42 guarantees 100% scientific reproducibility.
    - Keeps features in their original physical units (no unnecessary scaling for Random Forest).
    """
    print("\n" + "=" * 60)
    print("PREPARING DATASET A: CROP RECOMMENDATION SPLITS")
    print("=" * 60)

    if not os.path.exists(clean_path):
        clean_crop_recommendation()

    df = pd.read_csv(clean_path)
    print(f"Loaded clean crop recommendation data: {df.shape[0]} rows, {df.shape[1]} columns.")

    # Stratified train/test split
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=random_state
    )

    print(f"Train split shape: {train_df.shape[0]} rows (80.0%)")
    print(f"Test split shape: {test_df.shape[0]} rows (20.0%)")

    # Verify uniform class representation across splits
    train_class_counts = train_df["label"].value_counts()
    test_class_counts = test_df["label"].value_counts()
    assert (train_class_counts == 80).all(), "Every crop class in train set must have exactly 80 rows."
    assert (test_class_counts == 20).all(), "Every crop class in test set must have exactly 20 rows."
    print("Verified class stratification: exactly 80 train and 20 test records per crop class.")

    # Save splits
    train_df.to_csv(train_output_path, index=False)
    test_df.to_csv(test_output_path, index=False)
    print(f"Saved: {train_output_path}")
    print(f"Saved: {test_output_path}")

    return train_df, test_df


def prepare_crop_yield(
    clean_path: str = os.path.join("data", "processed", "crop_yield_clean.csv"),
    hilly_path: str = os.path.join("data", "processed", "crop_yield_hilly_regions.csv"),
    train_output_path: str = os.path.join("data", "processed", "crop_yield_train.csv"),
    test_output_path: str = os.path.join("data", "processed", "crop_yield_test.csv"),
    train_encoded_path: str = os.path.join("data", "processed", "crop_yield_train_encoded.csv"),
    test_encoded_path: str = os.path.join("data", "processed", "crop_yield_test_encoded.csv"),
    hilly_train_output_path: str = os.path.join("data", "processed", "crop_yield_hilly_train.csv"),
    hilly_test_output_path: str = os.path.join("data", "processed", "crop_yield_hilly_test.csv"),
    split_year_threshold: int = 2015
) -> dict:
    """
    Prepares train/test splits and model-ready datasets for Crop Yield Prediction.
    
    CRITICAL TECHNICAL DECISIONS:
    1. TARGET LEAKAGE PREVENTION:
       - 'Production' is explicitly dropped from all model inputs (train and test).
       - Reason: In Indian agricultural statistics, Yield = Production / Area.
         Including Production causes the model to trivially compute the division, yielding
         deceptively inflated accuracy while making the system unusable before harvest.
         
    2. CHRONOLOGICAL SPLIT STRATEGY:
       - Historical years 1997 to 2015 form the Training Set (15,265 rows, 78.2%).
       - Years 2016 to 2020 form the Testing Set (4,252 rows, 21.8%).
       - Rationale: Reflects the realistic deployment scenario of using historical records
         to forecast future harvests, preventing temporal information leakage.
         
    3. LEAKAGE-FREE CATEGORICAL ENCODING:
       - OneHotEncoder is fitted ONLY on the training split (years <= 2015).
       - Both train and test are transformed using the train-fitted encoder.
       
    4. SEPARATE HILLY REGION SPLITS:
       - Dedicated train and test splits for the 11 mountainous states.
    """
    print("\n" + "=" * 60)
    print("PREPARING DATASET B: CROP YIELD SPLITS & ENCODING")
    print("=" * 60)

    if not os.path.exists(clean_path) or not os.path.exists(hilly_path):
        clean_crop_yield()

    df = pd.read_csv(clean_path)
    df_hilly = pd.read_csv(hilly_path)

    # Step 1: Add agronomic features (Fertilizer_per_ha, Pesticide_per_ha, Yield_log1p)
    df = add_agronomic_features(df)
    df_hilly = add_agronomic_features(df_hilly)

    # Re-save the enhanced clean datasets
    df.to_csv(clean_path, index=False)
    df_hilly.to_csv(hilly_path, index=False)
    print("Added Fertilizer_per_ha, Pesticide_per_ha, and Yield_log1p to clean datasets.")

    # Step 2: TARGET LEAKAGE PREVENTION - Drop 'Production' before splitting
    cols_to_keep = [
        "Crop", "Crop_Year", "Season", "State", "Area",
        "Annual_Rainfall", "Fertilizer", "Pesticide",
        "Fertilizer_per_ha", "Pesticide_per_ha", "Yield", "Yield_log1p"
    ]
    df_model = df[cols_to_keep].copy()
    df_hilly_model = df_hilly[cols_to_keep].copy()

    assert "Production" not in df_model.columns, "CRITICAL ERROR: Production column must not be present in model data."
    print("Target leakage check passed: 'Production' excluded from model datasets.")

    # Step 3: Chronological Train / Test Split
    # Historical training: 1997-2015; Future evaluation: 2016-2020
    train_mask = df_model["Crop_Year"] <= split_year_threshold
    test_mask = df_model["Crop_Year"] > split_year_threshold

    train_df = df_model[train_mask].copy()
    test_df = df_model[test_mask].copy()

    print(f"\nNational Dataset Chronological Split (Split threshold: Year <= {split_year_threshold}):")
    print(f"  - Training records (1997-{split_year_threshold}): {len(train_df):,} rows ({len(train_df) / len(df_model):.1%})")
    print(f"  - Testing records ({split_year_threshold + 1}-2020): {len(test_df):,} rows ({len(test_df) / len(df_model):.1%})")

    # Save human-readable unencoded splits
    train_df.to_csv(train_output_path, index=False)
    test_df.to_csv(test_output_path, index=False)
    print(f"Saved unencoded training split: {train_output_path}")
    print(f"Saved unencoded testing split: {test_output_path}")

    # Step 4: Categorical One-Hot Encoding (fitted strictly on training split)
    categorical_cols = ["Crop", "Season", "State"]
    train_encoded, test_encoded, encoder, feature_names = encode_categorical_features(
        train_df,
        test_df,
        categorical_cols=categorical_cols,
        target_col="Yield"
    )

    # Save encoded splits for direct Phase 3 model ingestion
    train_encoded.to_csv(train_encoded_path, index=False)
    test_encoded.to_csv(test_encoded_path, index=False)
    print(f"Saved encoded training split: {train_encoded_path} (shape: {train_encoded.shape})")
    print(f"Saved encoded testing split: {test_encoded_path} (shape: {test_encoded.shape})")

    # Step 5: Save Feature Metadata for Phase 4 Web API
    save_feature_metadata(feature_names, categorical_cols)

    # Step 6: Chronological split for Hilly Regions subset
    hilly_train_mask = df_hilly_model["Crop_Year"] <= split_year_threshold
    hilly_test_mask = df_hilly_model["Crop_Year"] > split_year_threshold

    hilly_train_df = df_hilly_model[hilly_train_mask].copy()
    hilly_test_df = df_hilly_model[hilly_test_mask].copy()

    hilly_train_df.to_csv(hilly_train_output_path, index=False)
    hilly_test_df.to_csv(hilly_test_output_path, index=False)

    print(f"\nHilly Region Chronological Split:")
    print(f"  - Hilly training records: {len(hilly_train_df):,} rows ({len(hilly_train_df) / len(df_hilly_model):.1%})")
    print(f"  - Hilly testing records: {len(hilly_test_df):,} rows ({len(hilly_test_df) / len(df_hilly_model):.1%})")
    print(f"Saved hilly training split: {hilly_train_output_path}")
    print(f"Saved hilly testing split: {hilly_test_output_path}")

    return {
        "train_df": train_df,
        "test_df": test_df,
        "train_encoded": train_encoded,
        "test_encoded": test_encoded,
        "hilly_train_df": hilly_train_df,
        "hilly_test_df": hilly_test_df,
        "feature_names": feature_names
    }


def main():
    print("=" * 60)
    print("RUNNING COMPLETE PHASE 2 DATA PREPARATION PIPELINE")
    print("=" * 60)

    # Clean datasets
    clean_crop_recommendation()
    clean_crop_yield()

    # Prepare splits
    prepare_crop_recommendation()
    prepare_crop_yield()

    print("\n" + "=" * 60)
    print("PHASE 2 PIPELINE EXECUTED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
