"""
Crop Recommendation Service
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Steps:
1. Take the validated inputs (N, P, K, temperature, humidity, ph, rainfall).
2. Put them in a one-row table in the EXACT column order used in training.
3. Ask the trained Random Forest Classifier for the predicted crop and its probability.
4. Warn if any input is outside the range seen in the training data.
"""

import pandas as pd

from backend.model_loader import get_crop_feature_ranges, get_model_artifact
from backend.schemas import CropRecommendationRequest, CropRecommendationResponse


def predict_crop_recommendation(request: CropRecommendationRequest) -> CropRecommendationResponse:
    artifact = get_model_artifact("crop_recommendation")
    model = artifact["model"]
    feature_names = artifact["feature_names"]  # ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

    # Build a one-row table; selecting [feature_names] guarantees the training column order.
    input_values = request.model_dump()
    input_table = pd.DataFrame([input_values])[feature_names]

    # predict() returns the crop name; predict_proba() gives one probability per crop class.
    recommended_crop = str(model.predict(input_table)[0])
    probabilities = model.predict_proba(input_table)[0]
    crop_position = list(model.classes_).index(recommended_crop)
    model_confidence = float(probabilities[crop_position])

    # Compare each input with the min/max of the training data.
    # Outside that range the trees are extrapolating, so we tell the user.
    out_of_range = []
    for name, (low, high) in get_crop_feature_ranges().items():
        if not (low <= input_values[name] <= high):
            out_of_range.append(f"{name}={input_values[name]} (training range {low:g} to {high:g})")

    message = (
        f"The model recommends {recommended_crop} for the provided agricultural conditions "
        f"(model confidence {model_confidence:.0%})."
    )
    if out_of_range:
        message += " Some inputs are outside the training data range, so treat this result with caution."

    return CropRecommendationResponse(
        recommended_crop=recommended_crop,
        model_confidence=round(model_confidence, 4),
        message=message,
        out_of_training_range=out_of_range,
    )
