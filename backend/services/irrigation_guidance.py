"""
Irrigation Guidance Service (rule-based, NOT machine learning)
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Why rules and not a model?
Our datasets have no soil-moisture, evapotranspiration, irrigation-volume or growth-stage
measurements, so there is nothing to train an irrigation model on. We therefore give
simple, transparent, INDICATIVE advice and never a water quantity or schedule.

Where the thresholds come from
------------------------------
Dataset-derived (crop_recommendation.csv, 2,200 rows, same units as our inputs):
    rainfall    : 25th percentile = 64.6 mm  -> "low rainfall"  if below 65 mm
                  75th percentile = 124.3 mm -> "high rainfall" if 125 mm or more
    temperature : 75th percentile = 28.6 °C  -> "high temperature" if 29 °C or more
    humidity    : 25th percentile = 60.3 %   -> "low humidity" if below 60 %
  i.e. "low" / "high" mean "in the lowest / highest quarter of the dataset".

External agronomic guidance (qualitative only, no numbers taken from it):
    FAO Irrigation and Drainage Paper 56 (Allen et al., 1998) explains that crop water
    demand (evapotranspiration) rises with higher temperature and lower air humidity,
    and that rainfall reduces the irrigation needed. Our rules only use that DIRECTION.

Optional crop: we compare the rainfall with the average rainfall of that crop's rows
in the same dataset (a dataset fact, not an agronomic requirement).
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from backend.schemas import IrrigationGuidanceRequest, IrrigationGuidanceResponse

LOW_RAINFALL_MM = 65.0
HIGH_RAINFALL_MM = 125.0
HIGH_TEMPERATURE_C = 29.0
LOW_HUMIDITY_PERCENT = 60.0

CROP_DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "crop_recommendation_clean.csv"

NOTE = ("This is indicative guidance based on available environmental information, "
        "not a precise irrigation schedule or water quantity. Always check soil moisture in the field.")


class UnknownCropError(Exception):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


@lru_cache(maxsize=1)
def average_rainfall_per_crop():
    """Average rainfall (mm) of each crop's rows in the crop recommendation dataset. Read once."""
    data = pd.read_csv(CROP_DATA_PATH)
    return data.groupby("label")["rainfall"].mean().round(1).to_dict()


def generate_irrigation_guidance(request: IrrigationGuidanceRequest) -> IrrigationGuidanceResponse:
    rainfall = request.rainfall
    temperature = request.temperature
    humidity = request.humidity

    # Step 1: turn numbers into simple yes/no conditions.
    low_rain = rainfall < LOW_RAINFALL_MM
    high_rain = rainfall >= HIGH_RAINFALL_MM
    hot = temperature >= HIGH_TEMPERATURE_C
    dry_air = humidity < LOW_HUMIDITY_PERCENT

    rules = []
    if low_rain:
        rules.append(f"Rainfall {rainfall:g} mm is low (below {LOW_RAINFALL_MM:g} mm).")
    if high_rain:
        rules.append(f"Rainfall {rainfall:g} mm is high ({HIGH_RAINFALL_MM:g} mm or more).")
    if hot:
        rules.append(f"Temperature {temperature:g} °C is high ({HIGH_TEMPERATURE_C:g} °C or more).")
    if dry_air:
        rules.append(f"Humidity {humidity:g}% is low (below {LOW_HUMIDITY_PERCENT:g}%).")

    # Step 2: combine the conditions. Rainfall is checked first because it is the
    # direct water input; temperature and humidity change how fast water is used.
    if high_rain:
        level = "Lower"
        advice = ("Irrigation may be reduced due to recent rainfall. "
                  "Monitor soil moisture before irrigating and make sure excess water can drain.")
        if hot and dry_air:
            advice += " High temperature and low humidity may still dry the topsoil quickly."
    elif low_rain and (hot or dry_air):
        level = "Higher"
        advice = ("Irrigation may be required. Low rainfall together with "
                  + ("high temperature" if hot else "")
                  + (" and " if hot and dry_air else "")
                  + ("low humidity" if dry_air else "")
                  + " may increase water demand. Check soil moisture first.")
    elif low_rain:
        level = "Normal"
        advice = ("Rainfall is low but temperature and humidity are moderate. "
                  "Monitor soil moisture; irrigation may be required if the soil is dry.")
    elif hot and dry_air:
        level = "Higher"
        advice = ("Current environmental conditions may increase water demand "
                  "(high temperature and low humidity). Monitor soil moisture before irrigation.")
    else:
        level = "Normal"
        advice = "Monitor soil moisture before irrigation. Conditions are within the usual range of the dataset."

    if not rules:
        rules.append("No threshold was crossed: rainfall, temperature and humidity are in the typical range.")

    # Step 3 (optional): compare with the crop's average rainfall in the dataset.
    factors = ["Rainfall", "Temperature", "Humidity"]
    if request.crop:
        crop = request.crop.lower()
        crop_rainfall = average_rainfall_per_crop()
        if crop not in crop_rainfall:
            raise UnknownCropError(
                f"Unsupported crop '{request.crop}' for irrigation guidance.",
                ["Supported crops: " + ", ".join(sorted(crop_rainfall))],
            )
        factors.append("Crop")
        average = crop_rainfall[crop]
        if rainfall < average:
            advice += (f" In our dataset, {crop} records have an average rainfall of {average:g} mm; "
                       "the current rainfall is below that, so watch this crop's soil moisture closely.")
        else:
            advice += (f" The current rainfall is at or above the {average:g} mm average of "
                       f"{crop} records in our dataset.")
        rules.append(f"Compared with the dataset average rainfall for {crop} ({average:g} mm).")

    return IrrigationGuidanceResponse(
        irrigation_advice=advice,
        water_demand_level=level,
        rules_applied=rules,
        factors_considered=factors,
        note=NOTE,
    )
