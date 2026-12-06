"""
Request and Response Schemas (Pydantic)
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Every request body is checked here BEFORE it reaches a model. Pydantic rejects:
  - missing fields,
  - wrong data types (for example "abc" or "90" sent as text instead of a number),
  - NaN / Infinity values (allow_inf_nan=False),
  - values outside the allowed range (ge = ">=", gt = ">", le = "<="),
  - unknown extra fields (extra="forbid"), so nobody can send e.g. "Production".
FastAPI turns a rejected request into an HTTP 422 response with a clear message.

Why these bounds?
  - N, P, K, rainfall, area, fertilizer and pesticide cannot be negative.
  - pH is defined on a 0-14 scale; humidity is a percentage (0-100).
  - Upper limits are generous physical limits, NOT the training ranges, so unusual
    but real values are still accepted (the crop endpoint warns about them instead).
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

# Shared rules for all request bodies.
STRICT_INPUT = ConfigDict(
    strict=True,               # numbers must be JSON numbers, not text or true/false
    allow_inf_nan=False,       # reject NaN and Infinity
    extra="forbid",            # reject fields we do not expect
    str_strip_whitespace=True, # " Rice " is treated as "Rice"
)


# ---------------------------------------------------------------------------
# 1. CROP RECOMMENDATION
# ---------------------------------------------------------------------------

class CropRecommendationRequest(BaseModel):
    """The 7 features used to train the crop recommendation model, with the same names."""
    model_config = {
        **STRICT_INPUT,
        "json_schema_extra": {
            "example": {"N": 90, "P": 42, "K": 43, "temperature": 25.5,
                        "humidity": 80, "ph": 6.5, "rainfall": 200}
        },
    }

    N: float = Field(..., ge=0, le=500, description="Nitrogen content of soil (kg/ha ratio, as in the dataset)")
    P: float = Field(..., ge=0, le=500, description="Phosphorus content of soil (kg/ha ratio)")
    K: float = Field(..., ge=0, le=500, description="Potassium content of soil (kg/ha ratio)")
    temperature: float = Field(..., ge=-20, le=60, description="Temperature in °C")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity in %")
    ph: float = Field(..., ge=0, le=14, description="Soil pH (0-14)")
    rainfall: float = Field(..., ge=0, le=5000, description="Rainfall in mm (same scale as the dataset)")


class CropRecommendationResponse(BaseModel):
    success: bool = True
    recommended_crop: str = Field(..., description="Crop predicted by the Random Forest Classifier")
    model_confidence: float = Field(
        ..., description="Share of the 100 decision trees' probability given to this crop (0-1). "
                         "It is the model's confidence, not a guarantee of agricultural suitability.")
    message: str
    out_of_training_range: List[str] = Field(
        default_factory=list,
        description="Inputs outside the range seen in the training data (prediction is less reliable)")
    model_used: str = "Random Forest Classifier"


# ---------------------------------------------------------------------------
# 2. CROP-YIELD PREDICTION
# ---------------------------------------------------------------------------

class YieldPredictionRequest(BaseModel):
    """
    Inputs for the yield model. 'Production' is deliberately NOT an input:
    Yield = Production / Area, so using it would leak the answer (target leakage).
    Fertilizer_per_ha and Pesticide_per_ha are calculated by the backend.
    """
    model_config = {
        **STRICT_INPUT,
        "json_schema_extra": {
            "example": {"crop": "Rice", "state": "Assam", "season": "Kharif", "area": 1000,
                        "annual_rainfall": 2050, "fertilizer": 150000, "pesticide": 300}
        },
    }

    crop: str = Field(..., min_length=1, description="Crop name as in the dataset, e.g. 'Rice', 'Maize'")
    state: str = Field(..., min_length=1, description="Indian state, e.g. 'Assam', 'Uttarakhand'")
    season: str = Field(..., min_length=1, description="'Kharif', 'Rabi', 'Whole Year', 'Summer', 'Autumn' or 'Winter'")
    area: float = Field(..., gt=0, description="Cultivated area in hectares (must be more than 0)")
    annual_rainfall: float = Field(..., ge=0, le=15000, description="Annual rainfall in mm")
    fertilizer: float = Field(..., ge=0, description="Total fertilizer used in kg")
    pesticide: float = Field(..., ge=0, description="Total pesticide used in kg")


class YieldPredictionResponse(BaseModel):
    success: bool = True
    predicted_yield: float = Field(..., description="Predicted yield, converted back from log scale with expm1()")
    unit: str = "tonnes per hectare"
    model_used: str
    crop: str
    state: str
    season: str
    is_hilly_region: bool = Field(..., description="True if the state is one of the 11 hilly states of this project")
    fertilizer_per_ha: float = Field(..., description="Derived feature: fertilizer / area (kg/ha)")
    pesticide_per_ha: float = Field(..., description="Derived feature: pesticide / area (kg/ha)")
    message: str


# ---------------------------------------------------------------------------
# 3. IRRIGATION GUIDANCE
# ---------------------------------------------------------------------------

class IrrigationGuidanceRequest(BaseModel):
    """Same units as the crop recommendation dataset, so thresholds come from that dataset."""
    model_config = {
        **STRICT_INPUT,
        "json_schema_extra": {
            "example": {"rainfall": 45, "temperature": 31, "humidity": 50, "crop": "maize"}
        },
    }

    rainfall: float = Field(..., ge=0, le=5000, description="Rainfall in mm (crop recommendation dataset scale)")
    temperature: float = Field(..., ge=-20, le=60, description="Temperature in °C")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity in %")
    crop: Optional[str] = Field(None, description="Optional: one of the 22 crops of the crop recommendation dataset")


class IrrigationGuidanceResponse(BaseModel):
    success: bool = True
    irrigation_advice: str
    water_demand_level: str = Field(..., description="'Lower', 'Normal' or 'Higher' (indicative only)")
    rules_applied: List[str] = Field(..., description="Plain-language list of the rules that fired")
    factors_considered: List[str]
    note: str


# ---------------------------------------------------------------------------
# 4. GENERAL
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str = Field(..., description="'healthy' if every model loaded, otherwise 'degraded'")
    models_loaded: Dict[str, bool]
    selected_yield_model: str


class RootResponse(BaseModel):
    title: str
    version: str
    description: str
    endpoints: Dict[str, str]


class ErrorResponse(BaseModel):
    """Shape of every error returned by the API."""
    success: bool = False
    error: str
    details: Optional[List[str]] = None
