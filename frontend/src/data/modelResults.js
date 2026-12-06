// ---------------------------------------------------------------------------
// Verified Phase 3 evaluation results, shown on the Model Insights and Home pages.
// These are REPORTED numbers from earlier phases, not live predictions:
//   - models/model_metadata.json            (accuracy, precision, recall, F1, MAE, RMSE, R²)
//   - docs/phase3_model_development.md §5.3 (crop recommendation feature importance)
//   - docs/phase4_completion_report.md §E   (confusion matrix: 438 / 440 correct)
//   - tests/test_phase1_deliverables.py     (dataset sizes, 11 hilly states)
// tests/test_phase5_frontend.py checks the metric values against model_metadata.json.
// ---------------------------------------------------------------------------

export const cropRecommendationMetrics = {
  algorithm: 'Random Forest Classifier',
  inputFeatures: 7,
  cropClasses: 22,
  testAccuracy: 0.9955,
  macroPrecision: 0.9957,
  macroRecall: 0.9955,
  macroF1: 0.9955,
  testSamples: 440,
  correctSamples: 438,
  misclassifiedSamples: 2,
}

// The two misclassifications visible in the confusion matrix (docs/confusion_matrix_explanation.md).
export const misclassifications = [
  { actual: 'blackgram', predicted: 'maize' },
  { actual: 'rice', predicted: 'jute' },
]

// Yield models: held-out 2016-2020 test sets. MAE and RMSE in tonnes per hectare.
export const yieldModelComparison = [
  { metric: 'MAE', scope: 'Hilly states', randomForest: 0.504, xgboost: 0.833, lowerIsBetter: true },
  { metric: 'RMSE', scope: 'Hilly states', randomForest: 1.725, xgboost: 2.345, lowerIsBetter: true },
  { metric: 'R²', scope: 'Hilly states', randomForest: 0.945, xgboost: 0.898, lowerIsBetter: false },
  { metric: 'MAE', scope: 'All India', randomForest: 1.362, xgboost: 1.789, lowerIsBetter: true },
  { metric: 'RMSE', scope: 'All India', randomForest: 8.25, xgboost: 8.724, lowerIsBetter: true },
  { metric: 'R²', scope: 'All India', randomForest: 0.637, xgboost: 0.594, lowerIsBetter: false },
]

// Crop recommendation feature importance (Gini importance, percent of total).
export const cropFeatureImportance = [
  { feature: 'Rainfall', percent: 23.0 },
  { feature: 'Humidity', percent: 22.4 },
  { feature: 'Potassium (K)', percent: 17.5 },
  { feature: 'Phosphorus (P)', percent: 15.1 },
  { feature: 'Nitrogen (N)', percent: 9.6 },
  { feature: 'Temperature', percent: 7.2 },
  { feature: 'Soil pH', percent: 5.1 },
]

// Dataset facts (sizes of the datasets, NOT numbers of farms or farmers).
export const datasetFacts = [
  { value: '2,200', label: 'crop recommendation records', note: 'Dataset A rows' },
  { value: '22', label: 'crop categories', note: 'Dataset A classes' },
  { value: '19,689', label: 'historical crop-yield records', note: 'Dataset B rows, 1997–2020' },
  { value: '11', label: 'hilly / mountainous states', note: 'identified in Dataset B' },
]
