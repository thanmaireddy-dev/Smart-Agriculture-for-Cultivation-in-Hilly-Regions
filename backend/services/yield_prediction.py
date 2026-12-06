"""
Crop-Yield Prediction Service
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Rebuilds the exact 95-column input used to train the yield model in Phase 3:
  6 numeric columns : Area, Annual_Rainfall, Fertilizer, Pesticide,
                      Fertilizer_per_ha, Pesticide_per_ha
  89 one-hot columns: Crop_<name>, Season_<name>, State_<name>  (value 1 for the chosen ones, else 0)
'Production' and 'Crop_Year' are not used (same as Phase 3).

The model was trained on log1p(Yield), so its raw output is on the log scale.
We convert it back with expm1(): yield = e^(prediction) - 1, in tonnes per hectare.
(Yield in the dataset = Production in tonnes / Area in hectares.)
"""

import numpy as np
import pandas as pd

from backend.model_loader import get_selected_yield_model, get_supported_yield_categories
from backend.schemas import YieldPredictionRequest, YieldPredictionResponse

# The 11 hilly / mountainous states used throughout the project (same list as src/data_cleaning.py).
HILLY_STATES = [
    "Arunachal Pradesh", "Assam", "Himachal Pradesh", "Jammu and Kashmir", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Sikkim", "Tripura", "Uttarakhand",
]


class UnsupportedCategoryError(Exception):
    """Raised when crop, state or season was not seen during training."""

    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


def match_category(value, supported_values, field_name):
    """
    Finds the training spelling of a crop/state/season, ignoring upper/lower case.
    Unknown values are rejected: setting no one-hot column would silently give the
    model a wrong input, so we refuse instead of guessing.
    """
    lookup = {item.lower(): item for item in supported_values}
    if value.lower() not in lookup:
        raise UnsupportedCategoryError(
            f"Unsupported {field_name} '{value}'.",
            [f"Supported {field_name} values: " + ", ".join(sorted(supported_values))],
        )
    return lookup[value.lower()]


def predict_crop_yield(request: YieldPredictionRequest) -> YieldPredictionResponse:
    artifact, model_name = get_selected_yield_model()
    model = artifact["model"]
    feature_names = artifact["feature_names"]  # the 95 training columns, in order

    # Step 1: check the categories against those the model was trained on.
    crops, seasons, states = get_supported_yield_categories()
    crop = match_category(request.crop, crops, "crop")
    season = match_category(request.season, seasons, "season")
    state = match_category(request.state, states, "state")

    # Step 2: derived features, same formulas as Phase 2 (src/feature_engineering.py).
    fertilizer_per_ha = request.fertilizer / request.area
    pesticide_per_ha = request.pesticide / request.area

    # Step 3: start with every column = 0, then fill in the values (manual one-hot encoding).
    row = {column: 0.0 for column in feature_names}
    row["Area"] = request.area
    row["Annual_Rainfall"] = request.annual_rainfall
    row["Fertilizer"] = request.fertilizer
    row["Pesticide"] = request.pesticide
    row["Fertilizer_per_ha"] = fertilizer_per_ha
    row["Pesticide_per_ha"] = pesticide_per_ha
    row[f"Crop_{crop}"] = 1.0
    row[f"Season_{season}"] = 1.0
    row[f"State_{state}"] = 1.0

    # Step 4: one-row table with the exact training column order.
    input_table = pd.DataFrame([row])[feature_names]

    # Step 5: predict on log scale, then convert back to tonnes per hectare.
    log_prediction = float(model.predict(input_table)[0])
    predicted_yield = float(np.expm1(log_prediction))
    # Yield cannot be negative. RF outputs are averages of log1p(yield) >= 0, so this only
    # matters for XGBoost, whose raw output can dip slightly below 0.
    predicted_yield = max(predicted_yield, 0.0)

    is_hilly = state in HILLY_STATES
    message = (
        f"Predicted yield for {crop} in {state} ({season} season) is "
        f"{predicted_yield:.2f} tonnes per hectare, based on historical data from 1997-2015."
    )
    if not is_hilly:
        message += " Note: this state is outside the project's 11 hilly states."

    return YieldPredictionResponse(
        predicted_yield=round(predicted_yield, 3),
        model_used=model_name,
        crop=crop,
        state=state,
        season=season,
        is_hilly_region=is_hilly,
        fertilizer_per_ha=round(fertilizer_per_ha, 3),
        pesticide_per_ha=round(pesticide_per_ha, 4),
        message=message,
    )
