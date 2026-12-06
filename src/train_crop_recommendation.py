"""
Crop Recommendation Model Training & Evaluation Module
Project: Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase: Phase 3 - Machine Learning Model Development & Scientific Comparison

Task A: Crop Recommendation (Multi-Class Classification)
Algorithm: Random Forest Classifier
Inputs: 7 Soil and Climatic Features (N, P, K, temperature, humidity, ph, rainfall)
Target: label (22 crop classes)
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score


def train_crop_recommendation_model(
    train_path: str = os.path.join("data", "processed", "crop_recommendation_train.csv"),
    test_path: str = os.path.join("data", "processed", "crop_recommendation_test.csv"),
    model_save_path: str = os.path.join("models", "crop_recommendation_rf.joblib"),
    figures_dir: str = os.path.join("docs", "figures"),
    random_state: int = 42
) -> dict:
    """
    Trains and evaluates the Random Forest Classifier for Crop Recommendation.
    
    Scientific & Implementation Highlights:
    1. Algorithm: Random Forest Classifier (100 estimators, Gini impurity criterion).
    2. Inputs: 7 physical features in natural units (N, P, K in kg/ha; Temp in °C; Humidity %; pH; Rainfall in mm).
       Tree models evaluate independent thresholds (feature >= theta), making monotonic scaling unnecessary.
    3. Metrics: Accuracy, Macro Precision, Macro Recall, Macro F1 (macro average accounts equally for all 22 balanced classes).
    4. Overfitting Guard: Evaluates 5-fold cross-validation on train split and compares train vs test accuracy.
    5. Explainability: Generates feature importance chart and 22x22 confusion matrix.
    6. Artifact: Serializes model binary to models/crop_recommendation_rf.joblib for Phase 4 API reuse.
    """
    print("\n" + "=" * 60)
    print("TASK A: CROP RECOMMENDATION CLASSIFICATION (RANDOM FOREST)")
    print("=" * 60)

    # Step 1: Load preprocessed train and test splits
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Processed crop recommendation splits not found. Run Phase 2 data preparation first.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    target_col = "label"

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    print(f"Loaded training data: {X_train.shape[0]} samples across {y_train.nunique()} classes.")
    print(f"Loaded testing data:  {X_test.shape[0]} samples across {y_test.nunique()} classes.")
    print(f"Features utilized ({len(feature_cols)}): {feature_cols}")

    # Step 2: Initialize and train Random Forest Classifier
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1
    )

    # 5-fold cross validation on training set
    print("\nExecuting 5-Fold Stratified Cross-Validation on training set...")
    cv_scores = cross_val_score(rf_clf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Fit model on full training set
    rf_clf.fit(X_train, y_train)

    # Step 3: Evaluate on held-out test split
    y_pred_train = rf_clf.predict(X_train)
    y_pred_test = rf_clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    macro_precision = precision_score(y_test, y_pred_test, average="macro")
    macro_recall = recall_score(y_test, y_pred_test, average="macro")
    macro_f1 = f1_score(y_test, y_pred_test, average="macro")

    print("\n" + "-" * 40)
    print("MODEL EVALUATION RESULTS (HELD-OUT TEST SET)")
    print("-" * 40)
    print(f"Training Accuracy:  {train_acc * 100:.2f}%")
    print(f"Testing Accuracy:   {test_acc * 100:.2f}%")
    print(f"Macro Precision:    {macro_precision:.4f}")
    print(f"Macro Recall:       {macro_recall:.4f}")
    print(f"Macro F1-Score:     {macro_f1:.4f}")

    # Check misclassifications
    misclassified_mask = y_test != y_pred_test
    misclassified_count = misclassified_mask.sum()
    print(f"\nTotal test samples: {len(y_test)}")
    print(f"Correct predictions: {len(y_test) - misclassified_count} ({test_acc * 100:.2f}%)")
    print(f"Misclassifications: {misclassified_count} ({(1 - test_acc) * 100:.2f}%)")

    if misclassified_count > 0:
        print("\nMisclassified sample details:")
        mis_df = test_df[misclassified_mask].copy()
        mis_df["predicted_label"] = y_pred_test[misclassified_mask]
        for _, row in mis_df.iterrows():
            print(f"  - Actual: '{row['label']:12}' -> Predicted: '{row['predicted_label']:12}' "
                  f"[Rainfall: {row['rainfall']:.1f}mm, Humidity: {row['humidity']:.1f}%, Temp: {row['temperature']:.1f}°C, pH: {row['ph']:.2f}]")

    # Step 4: Extract Feature Importances
    importances = rf_clf.feature_importances_
    feat_imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    print("\nFeature Importances (Gini Impurity Reduction):")
    for _, r in feat_imp_df.iterrows():
        print(f"  - {r['Feature']:15}: {r['Importance']:.4f} ({r['Importance'] * 100:.1f}%)")

    # Step 5: Generate and save figures
    os.makedirs(figures_dir, exist_ok=True)

    # Figure 1: Confusion Matrix
    unique_labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred_test, labels=unique_labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=unique_labels,
        yticklabels=unique_labels,
        cbar=False
    )
    plt.title(f"Crop Recommendation Confusion Matrix (Test Accuracy: {test_acc * 100:.2f}%)", fontsize=14, pad=15)
    plt.xlabel("Predicted Crop Label", fontsize=12)
    plt.ylabel("Actual Crop Label", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    cm_path = os.path.join(figures_dir, "crop_rec_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\nSaved confusion matrix chart to: {cm_path}")

    # Figure 2: Feature Importance Bar Plot
    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=feat_imp_df,
        x="Importance",
        y="Feature",
        palette="viridis",
        hue="Feature",
        legend=False
    )
    plt.title("Crop Recommendation Feature Importances (Random Forest)", fontsize=13, pad=12)
    plt.xlabel("Relative Importance (Mean Decrease in Impurity)", fontsize=11)
    plt.ylabel("Soil & Climatic Features", fontsize=11)
    for idx, row in feat_imp_df.reset_index(drop=True).iterrows():
        plt.text(row["Importance"] + 0.005, idx, f"{row['Importance']:.3f}", va="center", fontsize=10)
    plt.xlim(0, max(importances) * 1.15)
    plt.tight_layout()
    fi_path = os.path.join(figures_dir, "crop_rec_feature_importance.png")
    plt.savefig(fi_path, dpi=300)
    plt.close()
    print(f"Saved feature importance chart to: {fi_path}")

    # Step 6: Save trained model binary
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump({
        "model": rf_clf,
        "feature_names": feature_cols,
        "target_classes": unique_labels,
        "metrics": {
            "test_accuracy": float(test_acc),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "cv_accuracy_mean": float(cv_scores.mean()),
            "cv_accuracy_std": float(cv_scores.std())
        }
    }, model_save_path)
    print(f"Saved trained Random Forest model artifact to: {model_save_path}")

    return {
        "model": rf_clf,
        "feature_cols": feature_cols,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "cv_accuracy_mean": cv_scores.mean(),
        "cv_accuracy_std": cv_scores.std(),
        "feature_importances": feat_imp_df.to_dict(orient="records")
    }


def main():
    train_crop_recommendation_model()
    print("\n[CROP RECOMMENDATION TRAINING COMPLETE]")


if __name__ == "__main__":
    main()

