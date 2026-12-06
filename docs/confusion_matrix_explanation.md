# Confusion Matrix: Crop Recommendation Model

**Project:** Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
**Task:** Crop recommendation (22-class classification)
**Model:** Random Forest Classifier (100 trees, Gini criterion, random_state 42), saved in `models/crop_recommendation_rf.joblib`
**Data used:** held-out test set `data/processed/crop_recommendation_test.csv` (440 rows, 20 per crop). Training rows are **not** used.
**Code:** `src/generate_confusion_matrix.py` (commented step by step for the viva)

Re-create the outputs at any time with:

```bash
python src/generate_confusion_matrix.py
```

![Confusion matrix](figures/confusion_matrix_crop_recommendation.png)

*Figure: 22 x 22 confusion matrix on the held-out test set. Rows = actual crop, columns = predicted crop.*

Numerical version: [`docs/figures/confusion_matrix_data.csv`](figures/confusion_matrix_data.csv)

---

## 1. What is a confusion matrix?

A confusion matrix is a table that compares the **actual** crop of each test record with the crop our model **predicted**.

- Each **row** is an actual crop (the true label in the dataset).
- Each **column** is a predicted crop (the model's answer).
- Cell (row *i*, column *j*) = how many test records of actual crop *i* were predicted as crop *j*.
- The **diagonal** (top-left to bottom-right) holds the **correct** predictions.
- Any number **off the diagonal** is a **misclassification**.

We have 22 crops, so the matrix is 22 x 22. All 22 crops are passed to `confusion_matrix()` in a fixed alphabetical order (the model's own class order), so every crop always gets its own row and column.

## 2. Why the held-out test set?

The Random Forest reaches 100% accuracy on its training data, because it has effectively memorised those rows. A matrix built from training predictions would show no mistakes and tell us nothing. The test rows were never seen during training, so the matrix shows how the model behaves on new inputs.

## 3. Results

| Item | Value |
|---|---|
| Matrix size | 22 x 22 |
| Test records | 440 |
| Correct (diagonal sum) | **438** |
| Misclassified (off-diagonal sum) | **2** |
| Accuracy | 438 / 440 = **99.55%** |

These numbers match the Phase 3 report (accuracy 99.55%, macro precision 0.9957, macro recall 0.9955, macro F1 0.9955). The Phase 4 test `test_confusion_matrix_uses_test_data` recomputes the matrix from the saved model and the test file and checks that it equals the saved CSV.

20 of the 22 crops were predicted correctly for all 20 of their test records.

## 4. TP, FP, FN and TN for one crop (example: rice)

For a multi-class problem we look at one crop at a time ("rice" vs "not rice"):

| Term | Meaning for rice | Where in the matrix | Value |
|---|---|---|---|
| **True Positive (TP)** | Actual rice, predicted rice | Diagonal cell (rice, rice) | **19** |
| **False Negative (FN)** | Actual rice, predicted as another crop | Rest of the rice **row** | **1** (predicted jute) |
| **False Positive (FP)** | Another crop wrongly predicted as rice | Rest of the rice **column** | **0** |
| **True Negative (TN)** | Not rice, and not predicted as rice | Everything outside the rice row and column | 440 − 19 − 1 − 0 = **420** |

From these:

- Recall (rice) = TP / (TP + FN) = 19 / 20 = **95.0%**: of all real rice records, 95% were found.
- Precision (rice) = TP / (TP + FP) = 19 / 19 = **100%**: every time the model said "rice", it was right.

A second example, **maize**: TP = 20, FN = 0, FP = 1 (one blackgram record predicted as maize), so recall = 100% and precision = 20 / 21 = **95.2%**.

## 5. The two misclassifications

Values below are read from the test file; the probabilities are the model's own `predict_proba()` output.

| Actual | Predicted | N | P | K | Temp (°C) | Humidity (%) | pH | Rainfall (mm) | Model probability |
|---|---|---|---|---|---|---|---|---|---|
| blackgram | maize | 60 | 59 | 22 | 31.87 | 66.74 | 7.19 | 74.22 | maize 0.58, blackgram 0.26 |
| rice | jute | 67 | 43 | 39 | 26.04 | 84.97 | 6.00 | 186.75 | jute 0.69, rice 0.31 |

Interpretation:

- **Rice → jute.** In the dataset, jute and rice both have high humidity (about 80%) and high rainfall (average 175 mm for jute, 236 mm for rice). This rice record's rainfall (186.75 mm) is close to the jute average, so the trees leaned towards jute. The correct crop was still the second choice.
- **Blackgram → maize.** Blackgram and maize records overlap in rainfall (average about 68 mm and 85 mm) and in humidity (about 65% for both). The correct crop was again the second choice.

In both cases the two crops have similar conditions in the dataset, so the mistakes are understandable rather than random.

## 6. Important distinction

A confusion matrix only applies to **classification** (predicting a category such as "rice"). Our **crop-yield** model is a **regression** model (it predicts a number in tonnes per hectare), so it is evaluated with **MAE, RMSE and R²**, not with a confusion matrix.
