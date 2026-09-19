"""
Data Inspection & Visualization Generator
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 1: Project Initialization, Dataset Discovery and Data Understanding

This script loads the raw agricultural datasets, performs exploratory statistical
inspection, checks data quality (nulls, duplicates, types, distributions), and generates
reproducible exploratory figures saved in docs/figures/.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication-quality plot aesthetic
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.dpi": 300
})

RAW_DATA_DIR = os.path.join("data", "raw")
FIGURES_DIR = os.path.join("docs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# List of recognized hilly and mountainous states in India
HILLY_STATES = [
    "Himachal Pradesh", "Uttarakhand", "Jammu and Kashmir",
    "Assam", "Meghalaya", "Sikkim", "Nagaland",
    "Manipur", "Mizoram", "Tripura", "Arunachal Pradesh"
]


def load_datasets():
    """Load raw agricultural datasets from data/raw/."""
    rec_path = os.path.join(RAW_DATA_DIR, "crop_recommendation.csv")
    yield_path = os.path.join(RAW_DATA_DIR, "crop_yield.csv")

    print(f"[+] Loading Crop Recommendation dataset from: {rec_path}")
    df_rec = pd.read_csv(rec_path)

    print(f"[+] Loading Crop Yield dataset from: {yield_path}")
    df_yield = pd.read_csv(yield_path)

    return df_rec, df_yield


def inspect_crop_recommendation(df: pd.DataFrame):
    """Perform baseline inspection of the Crop Recommendation dataset."""
    print("\n" + "=" * 70)
    print("DATASET A: CROP RECOMMENDATION INSPECTION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing Values:\n{df.isnull().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    print(f"Unique Target Classes (Crops): {df['label'].nunique()}")
    print("\nStatistical Summary (Numerical Features):")
    print(df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))

    print("\nClass Distribution:")
    print(df["label"].value_counts())


def inspect_crop_yield(df: pd.DataFrame):
    """Perform baseline inspection of the Crop Yield dataset."""
    print("\n" + "=" * 70)
    print("DATASET B: CROP YIELD INSPECTION")
    print("=" * 70)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing Values:\n{df.isnull().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    print(f"Unique Crops: {df['Crop'].nunique()}")
    print(f"Unique States: {df['State'].nunique()}")
    print(f"Unique Seasons: {list(df['Season'].str.strip().unique())}")
    print(f"Year Range: {df['Crop_Year'].min()} - {df['Crop_Year'].max()}")
    print("\nStatistical Summary (Numerical Features):")
    print(df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))

    # Inspect Hilly Region Representation
    hilly_records = df[df["State"].isin(HILLY_STATES)]
    print(f"\nHilly States Representation: {len(hilly_records)} records ({len(hilly_records) / len(df) * 100:.2f}% of dataset)")
    print("Records per Hilly State:")
    print(hilly_records["State"].value_counts())


def generate_visualizations(df_rec: pd.DataFrame, df_yield: pd.DataFrame):
    """Generate exploratory visualizations and save them to docs/figures/."""
    print("\n" + "=" * 70)
    print("GENERATING EXPLORATORY VISUALIZATIONS")
    print("=" * 70)

    # -------------------------------------------------------------
    # Figure 1: Crop Recommendation Class Balance
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    crop_counts = df_rec["label"].value_counts().sort_index()
    sns.barplot(x=crop_counts.index, y=crop_counts.values, hue=crop_counts.index, palette="crest", legend=False, ax=ax)
    ax.set_title("Dataset A: Crop Recommendation Class Frequency (Balanced 22 Crops)")
    ax.set_xlabel("Crop Label")
    ax.set_ylabel("Number of Samples")
    ax.set_xticks(range(len(crop_counts.index)))
    ax.set_xticklabels(crop_counts.index, rotation=45, ha="right")
    ax.set_ylim(0, 120)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha="center", va="center", xytext=(0, 5), textcoords="offset points", fontsize=9)
    plt.tight_layout()
    f1_path = os.path.join(FIGURES_DIR, "crop_rec_distribution.png")
    fig.savefig(f1_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved: {f1_path}")

    # -------------------------------------------------------------
    # Figure 2: Crop Recommendation Feature Correlation Heatmap
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))
    numeric_rec = df_rec.drop(columns=["label"])
    corr_rec = numeric_rec.corr()
    mask = np.triu(np.ones_like(corr_rec, dtype=bool))
    sns.heatmap(corr_rec, mask=mask, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Correlation Matrix: Soil Nutrients & Climate Variables")
    plt.tight_layout()
    f2_path = os.path.join(FIGURES_DIR, "crop_rec_correlations.png")
    fig.savefig(f2_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved: {f2_path}")

    # -------------------------------------------------------------
    # Figure 3: Crop Yield Target Distribution (Linear vs Log Scale)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Raw Yield distribution (clipped to 99th percentile for visual interpretability)
    p99 = np.percentile(df_yield["Yield"], 99)
    sns.histplot(df_yield[df_yield["Yield"] <= p99]["Yield"], bins=40, kde=True, color="#2b5c8f", ax=axes[0])
    axes[0].set_title(f"Yield Distribution (up to 99th percentile: {p99:.1f} t/ha)")
    axes[0].set_xlabel("Yield (tonnes/ha)")
    axes[0].set_ylabel("Count")

    # Log1p Yield distribution
    log_yield = np.log1p(df_yield["Yield"])
    sns.histplot(log_yield, bins=40, kde=True, color="#2e7d32", ax=axes[1])
    axes[1].set_title("Log-Transformed Yield Distribution: log1p(Yield)")
    axes[1].set_xlabel("log(1 + Yield)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    f3_path = os.path.join(FIGURES_DIR, "yield_distribution.png")
    fig.savefig(f3_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved: {f3_path}")

    # -------------------------------------------------------------
    # Figure 4: Yield Relationships with Annual Rainfall and Fertilizer
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Filter for standard grain/field crops excluding coconut outliers for visual clarity
    field_crops = df_yield[df_yield["Crop"] != "Coconut"]

    sns.scatterplot(
        data=field_crops.sample(n=min(2000, len(field_crops)), random_state=42),
        x="Annual_Rainfall", y="Yield", alpha=0.5, color="#1e88e5", ax=axes[0]
    )
    axes[0].set_title("Sampled Yield vs. Annual Rainfall (mm)")
    axes[0].set_xlabel("Annual Rainfall (mm)")
    axes[0].set_ylabel("Yield (t/ha)")
    axes[0].set_ylim(0, 30)

    # Fertilizer per unit area vs Yield
    field_crops = field_crops.copy()
    field_crops["Fertilizer_per_ha"] = field_crops["Fertilizer"] / (field_crops["Area"] + 1e-5)
    sns.scatterplot(
        data=field_crops.sample(n=min(2000, len(field_crops)), random_state=42),
        x="Fertilizer_per_ha", y="Yield", alpha=0.5, color="#43a047", ax=axes[1]
    )
    axes[1].set_title("Sampled Yield vs. Fertilizer Intensity (kg/ha)")
    axes[1].set_xlabel("Fertilizer Intensity (kg/ha)")
    axes[1].set_ylabel("Yield (t/ha)")
    axes[1].set_ylim(0, 30)
    axes[1].set_xlim(0, 500)
    plt.tight_layout()
    f4_path = os.path.join(FIGURES_DIR, "yield_vs_rainfall_fertilizer.png")
    fig.savefig(f4_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved: {f4_path}")

    # -------------------------------------------------------------
    # Figure 5: Hilly Region Breakdown
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    hilly_df = df_yield[df_yield["State"].isin(HILLY_STATES)].copy()

    # Records count per Hilly State
    state_counts = hilly_df["State"].value_counts()
    sns.barplot(y=state_counts.index, x=state_counts.values, hue=state_counts.index, palette="mako", legend=False, ax=axes[0])
    axes[0].set_title("Dataset Records for Indian Hilly States")
    axes[0].set_xlabel("Number of Records")
    axes[0].set_ylabel("State")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_width())}", (p.get_width(), p.get_y() + p.get_height() / 2.),
                         ha="left", va="center", xytext=(3, 0), textcoords="offset points", fontsize=9)

    # Median Yield by Hilly State (excluding Coconut)
    hilly_field = hilly_df[hilly_df["Crop"] != "Coconut"]
    median_yields = hilly_field.groupby("State")["Yield"].median().sort_values(ascending=False)
    sns.barplot(y=median_yields.index, x=median_yields.values, hue=median_yields.index, palette="viridis", legend=False, ax=axes[1])
    axes[1].set_title("Median Field Crop Yield by Hilly State (t/ha)")
    axes[1].set_xlabel("Median Yield (tonnes/hectare)")
    axes[1].set_ylabel("")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_width():.2f}", (p.get_width(), p.get_y() + p.get_height() / 2.),
                         ha="left", va="center", xytext=(3, 0), textcoords="offset points", fontsize=9)

    plt.tight_layout()
    f5_path = os.path.join(FIGURES_DIR, "hilly_region_yield_breakdown.png")
    fig.savefig(f5_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved: {f5_path}")


def main():
    print("======================================================================")
    print("SMART AGRICULTURE DECISION SUPPORT SYSTEM - PHASE 1 DATA INSPECTION")
    print("======================================================================")
    df_rec, df_yield = load_datasets()
    inspect_crop_recommendation(df_rec)
    inspect_crop_yield(df_yield)
    generate_visualizations(df_rec, df_yield)
    print("\n[OK] Phase 1 Data Inspection and Visualizations Completed Successfully!")


if __name__ == "__main__":
    main()
