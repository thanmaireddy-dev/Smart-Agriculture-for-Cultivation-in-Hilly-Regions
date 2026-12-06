"""
Confusion Matrix for the Crop Recommendation Model
Project: Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4 (mandatory academic deliverable requested by project faculty)

What this script does:
1. Loads the trained Random Forest Classifier saved in Phase 3.
2. Loads the held-out crop recommendation TEST set prepared in Phase 2 (440 rows).
3. Predicts a crop for every test row.
4. Compares actual crops with predicted crops using scikit-learn's confusion_matrix().
5. Saves the 22 x 22 matrix as a CSV file and as a heatmap image.

Run from anywhere:
    python src/generate_confusion_matrix.py

Important: a confusion matrix is only meaningful for CLASSIFICATION (predicting a
category such as "rice"). Our crop-yield model is a REGRESSION model (it predicts a
number in tonnes/ha), so it is evaluated with MAE, RMSE and R² instead.
"""

import os
import tempfile
from pathlib import Path

# Matplotlib needs a writable cache folder; the system temp folder works on Windows and Linux.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

import joblib
import matplotlib
matplotlib.use("Agg")  # Draw images to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

# All paths are built from the project root so the script works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "crop_recommendation_rf.joblib"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_recommendation_test.csv"

# Where the outputs are saved (both are referenced in the project documentation).
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "confusion_matrix_crop_recommendation.png"
CSV_PATH = PROJECT_ROOT / "docs" / "figures" / "confusion_matrix_data.csv"
# The Phase 3 report and Phase 3 tests refer to this older file name, so we keep it in sync.
PHASE3_FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "crop_rec_confusion_matrix.png"


def generate_confusion_matrix():
    """Builds, prints and saves the confusion matrix. Returns it as a DataFrame."""

    # ---- Step 1: Load the trained model saved in Phase 3 ----
    # The .joblib file holds a dictionary: the fitted model plus the feature order used in training.
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_names = artifact["feature_names"]  # ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

    # ---- Step 2: Load the held-out test data ----
    # We use the TEST split (never seen during training) so the matrix shows how the model
    # behaves on new, unseen records. Using training rows would hide mistakes, because the
    # Random Forest has 100% training accuracy (it has effectively memorised those rows).
    test_df = pd.read_csv(TEST_DATA_PATH)
    X_test = test_df[feature_names]       # same 7 features, same column order as training
    y_actual = test_df["label"]           # the true crop for each row

    # ---- Step 3: Predict a crop for each test row ----
    y_predicted = model.predict(X_test)

    # ---- Step 4: Fix the class order ----
    # We pass all 22 crop classes explicitly, in the model's own alphabetical order.
    # This guarantees a full 22 x 22 matrix with the same row/column order every time,
    # even if some crop were never predicted (it would then get a column of zeros
    # instead of silently disappearing from the matrix).
    crop_classes = list(model.classes_)
    assert len(crop_classes) == 22, f"Expected 22 crop classes, found {len(crop_classes)}"

    # ---- Step 5: Compute the confusion matrix ----
    # The confusion matrix compares the actual crop labels with the crops predicted by our model.
    # Rows represent the ACTUAL crop, columns represent the PREDICTED crop.
    # cm[i][j] = number of test rows whose actual crop is crop_classes[i]
    #            and whose predicted crop is crop_classes[j].
    cm = confusion_matrix(y_actual, y_predicted, labels=crop_classes)
    cm_df = pd.DataFrame(cm, index=crop_classes, columns=crop_classes)
    cm_df.index.name = "actual \\ predicted"

    # ---- Step 6: Summarise correct and wrong predictions ----
    # Values on the diagonal (actual == predicted) are CORRECT predictions.
    # Values outside the diagonal are MISCLASSIFICATIONS: the row tells us the real crop,
    # the column tells us which crop the model wrongly chose.
    total = int(cm.sum())
    correct = int(np.trace(cm))           # sum of the diagonal
    wrong = total - correct               # sum of everything off the diagonal
    accuracy = accuracy_score(y_actual, y_predicted)

    print(f"Test rows evaluated       : {total}")
    print(f"Correct (diagonal sum)    : {correct}")
    print(f"Misclassified (off-diag.) : {wrong}")
    print(f"Accuracy                  : {accuracy:.4%}")
    for i, actual_crop in enumerate(crop_classes):
        for j, predicted_crop in enumerate(crop_classes):
            if i != j and cm[i, j] > 0:
                print(f"  Actual '{actual_crop}' predicted as '{predicted_crop}': {cm[i, j]} row(s)")

    # ---- Step 7: Save the numbers as CSV ----
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    cm_df.to_csv(CSV_PATH)

    # ---- Step 8: Draw the heatmap ----
    # ConfusionMatrixDisplay draws the grid with the count written in each cell.
    # Darker cells = more rows. A good model gives a dark diagonal and light everything else.
    fig, ax = plt.subplots(figsize=(15, 13))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=crop_classes)
    display.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=60, colorbar=True)
    ax.set_xlabel("Predicted Crop", fontsize=13)
    ax.set_ylabel("Actual Crop", fontsize=13)
    ax.set_title(
        "Confusion Matrix - Crop Recommendation (Random Forest Classifier)\n"
        f"Held-out test set: {total} rows, {correct} correct, {wrong} misclassified "
        f"(accuracy {accuracy:.2%})",
        fontsize=14,
    )
    plt.tight_layout()

    # ---- Step 9: Save the figure ----
    # Main output: docs/figures/confusion_matrix_crop_recommendation.png
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    fig.savefig(PHASE3_FIGURE_PATH, dpi=150)
    plt.close(fig)

    print(f"Saved matrix CSV : {CSV_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved heatmap    : {FIGURE_PATH.relative_to(PROJECT_ROOT)}")
    return cm_df


if __name__ == "__main__":
    generate_confusion_matrix()
