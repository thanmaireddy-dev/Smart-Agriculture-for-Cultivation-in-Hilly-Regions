"""
Feature Engineering Module for Smart Agriculture Decision Support System
Project: Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase: Phase 2 - Data Preprocessing, Feature Engineering & Cleaning

Responsibilities:
1. Compute agronomic input intensity ratios (Fertilizer per hectare, Pesticide per hectare)
2. Prevent Target Leakage by strictly excluding 'Production' from input features
3. Compute logarithmic target transformation: log1p(Yield) and provide inverse function
4. Implement categorical One-Hot Encoding fitted strictly on training data (no test data leakage)
5. Export feature metadata and column names for future Phase 3 modeling and Phase 4 API inference
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def add_agronomic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-justified agricultural input intensity ratios.
    
    Features engineered:
    1. Fertilizer_per_ha = Fertilizer / Area (kg/ha)
       - Normalizes absolute chemical fertilizer application by cultivated farm area.
       - Allows fair comparison across different landholding sizes (small terraces vs large plains).
    2. Pesticide_per_ha = Pesticide / Area (kg/ha)
       - Normalizes absolute chemical pesticide application by cultivated farm area.
    3. Yield_log1p = log(1 + Yield)
       - Normalizes the heavily right-skewed yield target for stable regression gradient updates.
       
    Safety:
    - Verifies Area > 0 to guarantee division-by-zero errors never occur.
    """
    df = df.copy()

    # Safety assertion: Area must be positive for valid per-hectare ratios
    assert (df["Area"] <= 0).sum() == 0, "Area column contains non-positive values; cannot compute ratios."

    # Compute intensity ratios (kg per hectare)
    df["Fertilizer_per_ha"] = df["Fertilizer"] / df["Area"]
    df["Pesticide_per_ha"] = df["Pesticide"] / df["Area"]

    # Target transformation: log(1 + Yield)
    # Reduces skewness from ~21.57 down to ~1.94, protecting against outlier-dominated loss
    df["Yield_log1p"] = np.log1p(df["Yield"])

    return df


def inverse_yield_transform(log1p_yield: np.ndarray | pd.Series | float) -> np.ndarray | pd.Series | float:
    """
    Inverse transform to convert log1p-predicted yields back into original tonnes/hectare.
    Formula: Yield = exp(Yield_log1p) - 1
    """
    return np.expm1(log1p_yield)


def get_model_features_and_target(
    df: pd.DataFrame,
    target_col: str = "Yield",
    include_production: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extracts predictor features (X) and target variable (y).
    
    CRITICAL TARGET LEAKAGE PREVENTION:
    - In Indian agricultural statistics, Yield is directly derived as Production / Area.
    - If 'Production' is provided to the model during training, the model will simply learn
      the arithmetic identity (Production / Area = Yield), achieving near-100% artificial accuracy.
    - However, before harvest, a farmer or extension officer NEVER knows the final harvest production!
    - Therefore, by default, 'Production' is strictly EXCLUDED from predictor features (X).
    """
    df = df.copy()

    if not include_production and "Production" in df.columns:
        df = df.drop(columns=["Production"])

    # Separate target
    assert target_col in df.columns, f"Target column '{target_col}' not found in dataframe."
    y = df[target_col]

    # Drop target columns from feature matrix X
    drop_cols = [target_col]
    if "Yield_log1p" in df.columns and target_col != "Yield_log1p":
        drop_cols.append("Yield_log1p")
    if "Yield" in df.columns and target_col != "Yield":
        drop_cols.append("Yield")

    X = df.drop(columns=drop_cols)

    return X, y


def encode_categorical_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_cols: list[str] = ["Crop", "Season", "State"],
    target_col: str = "Yield"
) -> tuple[pd.DataFrame, pd.DataFrame, OneHotEncoder, list[str]]:
    """
    Performs One-Hot Encoding on categorical columns.
    
    LEAKAGE-FREE ENCODING RULE:
    - The OneHotEncoder is fitted ONLY on the training dataset (train_df).
    - The fitted encoder then transforms both train_df and test_df.
    - handle_unknown='ignore' ensures any rare category in the test set
      receives all 0s without throwing runtime errors or causing data leakage.
      
    Returns:
    - train_encoded_df: Full training DataFrame with one-hot columns and target
    - test_encoded_df: Full testing DataFrame with one-hot columns and target
    - encoder: Fitted OneHotEncoder object
    - feature_names: List of all input feature column names
    """
    print(f"\nEncoding categorical columns: {categorical_cols}")

    # Verify input columns exist
    for col in categorical_cols:
        assert col in train_df.columns, f"Categorical column '{col}' missing from training dataframe."
        assert col in test_df.columns, f"Categorical column '{col}' missing from testing dataframe."

    # Fit encoder strictly on train split
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train_df[categorical_cols])

    # Get one-hot column names
    encoded_col_names = encoder.get_feature_names_out(categorical_cols).tolist()
    print(f"Generated {len(encoded_col_names)} one-hot encoded binary features.")

    # Transform train categorical features
    train_cat_encoded = pd.DataFrame(
        encoder.transform(train_df[categorical_cols]),
        columns=encoded_col_names,
        index=train_df.index
    )

    # Transform test categorical features
    test_cat_encoded = pd.DataFrame(
        encoder.transform(test_df[categorical_cols]),
        columns=encoded_col_names,
        index=test_df.index
    )

    # Identify non-categorical features
    non_cat_cols = [c for c in train_df.columns if c not in categorical_cols]

    # Combine non-categorical columns + one-hot encoded columns
    train_encoded = pd.concat([train_df[non_cat_cols], train_cat_encoded], axis=1)
    test_encoded = pd.concat([test_df[non_cat_cols], test_cat_encoded], axis=1)

    # Exclude target columns and 'Production' from input feature list
    excluded = [target_col, "Yield", "Yield_log1p", "Production"]
    feature_names = [c for c in train_encoded.columns if c not in excluded]

    print(f"Model-ready features count: {len(feature_names)}")

    return train_encoded, test_encoded, encoder, feature_names


def save_feature_metadata(
    feature_names: list[str],
    categorical_cols: list[str],
    output_path: str = os.path.join("data", "processed", "feature_metadata.json")
):
    """Saves feature names and encoding metadata to JSON for Phase 4 web API reference."""
    metadata = {
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "categorical_columns_original": categorical_cols,
        "excluded_features": ["Production"],
        "exclusion_reason": "Production directly defines Yield (Yield = Production / Area). Excluded to prevent target leakage."
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved feature metadata to: {output_path}")


def main():
    print("=" * 60)
    print("FEATURE ENGINEERING MODULE INSPECTION")
    print("=" * 60)
    
    clean_yield_path = os.path.join("data", "processed", "crop_yield_clean.csv")
    if not os.path.exists(clean_yield_path):
        print(f"Clean crop yield dataset not found at {clean_yield_path}. Run data_cleaning.py first.")
        return

    df = pd.read_csv(clean_yield_path)
    df_feat = add_agronomic_features(df)
    print(f"Added agronomic features. New columns: Fertilizer_per_ha, Pesticide_per_ha, Yield_log1p")
    print(df_feat[["Crop", "Area", "Fertilizer_per_ha", "Pesticide_per_ha", "Yield", "Yield_log1p"]].head())

    X, y = get_model_features_and_target(df_feat, target_col="Yield")
    print(f"\nTarget leakage prevention check:")
    print(f"  - 'Production' in X columns: {'Production' in X.columns} (Expected: False)")
    print(f"  - Target column: {y.name}")
    print(f"  - Features count: {X.shape[1]}")


if __name__ == "__main__":
    main()

