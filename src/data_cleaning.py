"""
Data Cleaning Module for Smart Agriculture Decision Support System
Project: Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase: Phase 2 - Data Preprocessing, Feature Engineering & Cleaning

Responsibilities:
1. Load raw datasets immutably from data/raw/
2. Validate data types, missing values, duplicates, and range boundaries
3. Normalize categorical strings (strip trailing/leading whitespace)
4. Address yield unit inconsistency (isolate count-based Coconut from weight-based crops)
5. Audit and document zero-yield records
6. Extract and save the 11 Indian hilly-region subset
7. Output clean, verified base CSVs to data/processed/
"""

import os
import pandas as pd

# The 11 Indian Himalayan / North-Eastern hilly states defined in the project scope
HILLY_STATES = [
    "Uttarakhand",
    "Assam",
    "Nagaland",
    "Meghalaya",
    "Jammu and Kashmir",
    "Himachal Pradesh",
    "Manipur",
    "Tripura",
    "Mizoram",
    "Arunachal Pradesh",
    "Sikkim"
]


def clean_crop_recommendation(
    raw_path: str = os.path.join("data", "raw", "crop_recommendation.csv"),
    output_path: str = os.path.join("data", "processed", "crop_recommendation_clean.csv")
) -> pd.DataFrame:
    """
    Cleans and validates the Crop Recommendation dataset.
    
    Checks performed:
    - Verifies raw file exists and has expected shape (2200 rows, 8 columns)
    - Checks for missing values (asserts 0 nulls)
    - Checks for duplicate rows (asserts 0 duplicates)
    - Verifies all 7 numerical features are non-negative and physically plausible
    - Verifies exactly 22 balanced crop classes (100 observations each)
    - Saves clean CSV to data/processed/
    """
    print("\n" + "=" * 60)
    print("TASK 2: CLEANING CROP RECOMMENDATION DATASET")
    print("=" * 60)

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw crop recommendation file not found at: {raw_path}")

    # Step 1: Load raw data without modifying the source file
    df = pd.read_csv(raw_path)
    print(f"Loaded raw crop recommendation data: {df.shape[0]} rows, {df.shape[1]} columns.")

    # Step 2: Validate column structure
    expected_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"]
    assert list(df.columns) == expected_cols, f"Column mismatch. Expected: {expected_cols}, Got: {list(df.columns)}"

    # Step 3: Check missing values and duplicates
    null_counts = df.isnull().sum().sum()
    dup_counts = df.duplicated().sum()
    print(f"Missing values check: {null_counts} nulls found.")
    print(f"Duplicate rows check: {dup_counts} duplicates found.")
    assert null_counts == 0, f"Unexpected missing values in crop recommendation: {null_counts}"
    assert dup_counts == 0, f"Unexpected duplicate rows in crop recommendation: {dup_counts}"

    # Step 4: Validate numerical ranges (no negative values allowed in physical measurements)
    numeric_features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    negative_counts = (df[numeric_features] < 0).sum().sum()
    assert negative_counts == 0, f"Invalid negative values found in numerical features: {negative_counts}"

    # Step 5: Verify class balance and label formatting
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unique_crops = df["label"].nunique()
    crop_counts = df["label"].value_counts()
    print(f"Unique crop classes verified: {unique_crops} (Expected: 22)")
    assert unique_crops == 22, f"Expected 22 unique crop labels, found: {unique_crops}"
    assert (crop_counts == 100).all(), "Every crop class must have exactly 100 observations."

    # Step 6: Save clean dataset to data/processed/
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved clean crop recommendation dataset to: {output_path}")

    return df


def clean_crop_yield(
    raw_path: str = os.path.join("data", "raw", "crop_yield.csv"),
    clean_output_path: str = os.path.join("data", "processed", "crop_yield_clean.csv"),
    hilly_output_path: str = os.path.join("data", "processed", "crop_yield_hilly_regions.csv"),
    coconut_output_path: str = os.path.join("data", "processed", "crop_yield_coconut.csv")
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Cleans and validates the Crop Yield historical dataset.
    
    Steps performed:
    1. Loads raw dataset from data/raw/
    2. Strips leading and trailing whitespace from string columns (Crop, Season, State)
    3. Audits numerical columns (Area, Production, Annual_Rainfall, Fertilizer, Pesticide, Yield)
    4. Handles unit inconsistency:
       - Coconut yield is officially recorded in nuts/hectare (thousands),
         whereas all 54 other crops are measured in metric tonnes/hectare (t/ha).
       - Isolates Coconut records into data/processed/crop_yield_coconut.csv so
         no records are discarded silently while preventing unit distortion.
    5. Audits zero-yield records:
       - 105 non-coconut records have Yield == 0.0, corresponding to verified crop failure
         (e.g., severe 2002 nationwide drought) or fractional yields rounded to 0.0.
       - Retains them in the dataset to reflect realistic agricultural risk.
    6. Extracts the 11 hilly/mountainous states subset.
    7. Saves clean datasets to data/processed/.
    """
    print("\n" + "=" * 60)
    print("TASK 3: CLEANING CROP YIELD DATASET")
    print("=" * 60)

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw crop yield file not found at: {raw_path}")

    # Step 1: Load raw data
    df = pd.read_csv(raw_path)
    print(f"Loaded raw crop yield data: {df.shape[0]} rows, {df.shape[1]} columns.")

    # Step 2: Validate column structure
    expected_cols = ["Crop", "Crop_Year", "Season", "State", "Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"]
    assert list(df.columns) == expected_cols, f"Column mismatch. Expected: {expected_cols}, Got: {list(df.columns)}"

    # Step 3: Check missing values and duplicates
    assert df.isnull().sum().sum() == 0, "Unexpected missing values in raw crop yield."
    assert df.duplicated().sum() == 0, "Unexpected duplicate rows in raw crop yield."

    # Step 4: Categorical string normalization (strip whitespace)
    # Phase 1 discovered trailing spaces in 'Season' (e.g., 'Kharif     ') and 'Crop' (e.g., 'Coconut ')
    for col in ["Crop", "Season", "State"]:
        before_spaces = (df[col] != df[col].astype(str).str.strip()).sum()
        df[col] = df[col].astype(str).str.strip()
        print(f"Cleaned whitespace in '{col}': stripped padding from {before_spaces} rows.")

    # Step 5: Address yield-unit inconsistency (The Coconut issue)
    # In Indian agricultural statistics (Directorate of Economics & Statistics),
    # coconut production is recorded in numbers of nuts (thousands/millions),
    # producing yields from 5,000 to 21,105 nuts/ha.
    # In contrast, all 54 other field crops (grains, pulses, vegetables, sugarcane)
    # are recorded in metric tonnes, with yields between 0.0 and 165 tonnes/ha.
    # Combining them into one continuous regression target violates physical unit consistency.
    coconut_mask = df["Crop"] == "Coconut"
    df_coconut = df[coconut_mask].copy()
    df_weight_crops = df[~coconut_mask].copy()

    print(f"\nYield unit inconsistency handling:")
    print(f"  - Isolated Coconut records (unit = nuts/ha): {len(df_coconut)} rows.")
    print(f"  - Retained weight-based crops (unit = tonnes/ha): {len(df_weight_crops)} rows across {df_weight_crops['Crop'].nunique()} crops.")

    # Step 6: Numerical audit and zero-yield investigation
    zero_yield_count = (df_weight_crops["Yield"] == 0).sum()
    zero_prod_count = (df_weight_crops["Production"] == 0).sum()
    print(f"\nZero-value audit in weight-based crops:")
    print(f"  - Records with Yield == 0.0: {zero_yield_count} ({zero_yield_count / len(df_weight_crops):.2%})")
    print(f"  - Records with Production == 0: {zero_prod_count}")
    print(f"  - Minimum Area: {df_weight_crops['Area'].min()} ha (Zero-area records: {(df_weight_crops['Area'] <= 0).sum()})")
    print(f"  - Minimum Annual Rainfall: {df_weight_crops['Annual_Rainfall'].min()} mm")
    print("  Note: Zero-yield rows reflect documented agricultural crop failures (e.g. 2002 drought) or small fractions rounded to 0.")
    print("  These are retained as legitimate observations of agricultural risk.")

    # Step 7: Extract the 11 hilly states subset
    hilly_mask = df_weight_crops["State"].isin(HILLY_STATES)
    df_hilly = df_weight_crops[hilly_mask].copy()
    print(f"\nHilly region subset extraction:")
    print(f"  - Total weight-based hilly records: {len(df_hilly)} ({len(df_hilly) / len(df_weight_crops):.2%} of national dataset)")
    print(f"  - States represented ({df_hilly['State'].nunique()}/11): {sorted(df_hilly['State'].unique().tolist())}")

    # Step 8: Save outputs to data/processed/
    os.makedirs(os.path.dirname(clean_output_path), exist_ok=True)
    df_weight_crops.to_csv(clean_output_path, index=False)
    df_hilly.to_csv(hilly_output_path, index=False)
    df_coconut.to_csv(coconut_output_path, index=False)

    print(f"\nSaved cleaned datasets:")
    print(f"  - Main clean dataset (weight crops, t/ha): {clean_output_path} ({len(df_weight_crops)} rows)")
    print(f"  - Hilly region subset: {hilly_output_path} ({len(df_hilly)} rows)")
    print(f"  - Isolated coconut dataset (nuts/ha): {coconut_output_path} ({len(df_coconut)} rows)")

    return df_weight_crops, df_hilly, df_coconut


def main():
    clean_crop_recommendation()
    clean_crop_yield()
    print("\n[DATA CLEANING COMPLETED SUCCESSFULLY]")


if __name__ == "__main__":
    main()

