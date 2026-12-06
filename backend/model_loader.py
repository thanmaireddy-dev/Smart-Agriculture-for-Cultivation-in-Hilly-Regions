"""
Model Loader
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Loads the three trained models (saved in Phase 3) and their metadata ONE time,
keeps them in memory, and hands them to the services on every request.
Loading the 130 MB Random Forest yield model takes a few seconds, so reloading it
for each request would make the API very slow.

Each .joblib file is a Python dictionary created in Phase 3:
    {"model": <fitted model>, "feature_names": [...], ...}
"feature_names" is the exact column order used in training. The services always
build their input table in this order before calling model.predict().
"""

import json
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
CROP_TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_recommendation_train.csv"

# The model files we expect in models/ (names checked against the repository in Phase 4).
MODEL_FILES = {
    "crop_recommendation": "crop_recommendation_rf.joblib",
    "crop_yield_rf": "crop_yield_rf.joblib",
    "crop_yield_xgboost": "crop_yield_xgboost.joblib",
}

# Human-readable names, used in API responses.
MODEL_DISPLAY_NAMES = {
    "crop_yield_rf": "Random Forest Regressor",
    "crop_yield_xgboost": "XGBoost Regressor",
}

# ---------------------------------------------------------------------------
# CONFIGURATION: which yield model the API uses.
# Phase 3 evaluation on the held-out 2016-2020 test set (re-verified in Phase 4):
#   Hilly states : RF  MAE 0.504, RMSE 1.725, R² 0.945 | XGB MAE 0.833, RMSE 2.345, R² 0.898
#   All India    : RF  MAE 1.362, RMSE 8.250, R² 0.637 | XGB MAE 1.789, RMSE 8.724, R² 0.594
# Random Forest is better on every metric, so it is the selected model.
# Change this one line to "crop_yield_xgboost" to switch models.
# ---------------------------------------------------------------------------
SELECTED_YIELD_MODEL = "crop_yield_rf"

# Everything loaded is stored in this dictionary (our simple in-memory cache).
_cache = {
    "models": {},          # model key -> artifact dictionary
    "load_status": {},     # model key -> True / False
    "metadata": None,
    "crop_feature_ranges": None,
    "loaded": False,
}


def load_all_models():
    """
    Loads every model file plus the metadata into memory.
    A missing or corrupted file does not crash the server: it is marked as not loaded,
    a clear message is printed, and the endpoint that needs it returns HTTP 503.
    Returns a dictionary such as {"crop_recommendation": True, ...}.
    """
    for key, file_name in MODEL_FILES.items():
        path = MODELS_DIR / file_name
        try:
            artifact = joblib.load(path)
            check_artifact(artifact, file_name)
            _cache["models"][key] = artifact
            _cache["load_status"][key] = True
            print(f"[MODEL LOADER] Loaded {file_name} ({len(artifact['feature_names'])} features)")
        except FileNotFoundError:
            _cache["load_status"][key] = False
            print(f"[MODEL LOADER] ERROR: models/{file_name} is missing.")
        except Exception as error:  # corrupted file, wrong format, version problem ...
            _cache["load_status"][key] = False
            print(f"[MODEL LOADER] ERROR: could not load models/{file_name}: {error}")

    # Metadata: evaluation results and the reasons for model selection.
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _cache["metadata"] = json.load(f)
        _cache["load_status"]["metadata"] = True
    except Exception as error:
        _cache["load_status"]["metadata"] = False
        print(f"[MODEL LOADER] ERROR: could not read model_metadata.json: {error}")

    # Training-data value ranges of the 7 crop recommendation features.
    # Used only to WARN the user when an input lies outside what the model has seen.
    try:
        train_df = pd.read_csv(CROP_TRAIN_DATA_PATH)
        features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        _cache["crop_feature_ranges"] = {
            name: (float(train_df[name].min()), float(train_df[name].max())) for name in features
        }
    except Exception as error:
        _cache["crop_feature_ranges"] = {}
        print(f"[MODEL LOADER] WARNING: training ranges unavailable: {error}")

    _cache["loaded"] = True
    return dict(_cache["load_status"])


def check_artifact(artifact, file_name):
    """
    Safety check: the saved feature list must match the order the model was fitted with.
    scikit-learn and XGBoost models remember their training column names, so we compare them.
    """
    if not isinstance(artifact, dict) or "model" not in artifact or "feature_names" not in artifact:
        raise ValueError(f"{file_name} does not contain 'model' and 'feature_names'")

    model = artifact["model"]
    saved_order = list(artifact["feature_names"])
    fitted_order = getattr(model, "feature_names_in_", None)
    if fitted_order is None and hasattr(model, "get_booster"):  # XGBoost stores names here
        fitted_order = model.get_booster().feature_names
    if fitted_order is not None and list(fitted_order) != saved_order:
        raise ValueError(f"{file_name}: saved feature order differs from the fitted model")


def ensure_loaded():
    """Loads the models the first time they are needed (normally already done at startup)."""
    if not _cache["loaded"]:
        load_all_models()


def get_model_artifact(key):
    """Returns the artifact dictionary for one model, or raises ModelNotAvailableError."""
    ensure_loaded()
    if not _cache["load_status"].get(key):
        raise ModelNotAvailableError(f"The {key} model is not available on the server.")
    return _cache["models"][key]


def get_selected_yield_model():
    """Returns (artifact, display name) of the configured yield model."""
    return get_model_artifact(SELECTED_YIELD_MODEL), MODEL_DISPLAY_NAMES[SELECTED_YIELD_MODEL]


def get_load_status():
    """Returns the load status of each model, without loading them again."""
    ensure_loaded()
    return dict(_cache["load_status"])


def get_model_metadata():
    ensure_loaded()
    return _cache["metadata"] or {}


def get_crop_feature_ranges():
    ensure_loaded()
    return _cache["crop_feature_ranges"] or {}


def get_supported_yield_categories():
    """
    The crops, seasons and states the yield model knows, read from its one-hot column names.
    Example: the column "Crop_Rice" means "Rice" is a supported crop.
    The model can only make sense of categories it saw in training.
    """
    feature_names = get_selected_yield_model()[0]["feature_names"]
    crops = [name[len("Crop_"):] for name in feature_names if name.startswith("Crop_")]
    seasons = [name[len("Season_"):] for name in feature_names if name.startswith("Season_")]
    states = [name[len("State_"):] for name in feature_names if name.startswith("State_")]
    return crops, seasons, states


class ModelNotAvailableError(Exception):
    """Raised when a model file was missing or could not be loaded."""
