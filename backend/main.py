"""
FastAPI Application (entry point of the backend)
Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions
Phase 4: Backend API & Decision Support Engine Development

Request flow:
  frontend --JSON--> endpoint below --> Pydantic schema validates input (schemas.py)
           --> service function (services/*.py) --> trained model from memory (model_loader.py)
           --> JSON response back to the frontend

Start the server from the project root:
    uvicorn backend.main:app --reload
Interactive documentation: http://127.0.0.1:8000/docs
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Make "import backend..." work no matter which folder the server is started from.
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.model_loader import (
    MODEL_DISPLAY_NAMES,
    SELECTED_YIELD_MODEL,
    ModelNotAvailableError,
    get_load_status,
    load_all_models,
)
from backend.schemas import (
    CropRecommendationRequest,
    CropRecommendationResponse,
    ErrorResponse,
    HealthResponse,
    IrrigationGuidanceRequest,
    IrrigationGuidanceResponse,
    RootResponse,
    YieldPredictionRequest,
    YieldPredictionResponse,
)
from backend.services.crop_recommendation import predict_crop_recommendation
from backend.services.irrigation_guidance import UnknownCropError, generate_irrigation_guidance
from backend.services.yield_prediction import UnsupportedCategoryError, predict_crop_yield


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: load all models into memory.
    print("[STARTUP] Loading models ...")
    print(f"[STARTUP] Model status: {load_all_models()}")
    yield


app = FastAPI(
    title="Smart Agriculture Decision Support API",
    version="1.0.0",
    description=(
        "Backend for crop recommendation, crop-yield prediction and basic irrigation guidance "
        "for hilly regions. B.Tech major project. Predictions come from models trained on "
        "public datasets and are decision support, not guarantees."
    ),
    lifespan=lifespan,
)

# Allow the Phase 5 web frontend (served from another port) to call this API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Error responses shown in /docs for the prediction endpoints.
ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Unsupported crop, state or season"},
    422: {"model": ErrorResponse, "description": "Missing or invalid input"},
    503: {"model": ErrorResponse, "description": "Required model is not loaded"},
}


# ---------------------------------------------------------------------------
# ERROR HANDLING
# All errors use the same JSON shape: {"success": false, "error": "...", "details": [...]}
# No stack traces or file paths are ever sent to the client.
# ---------------------------------------------------------------------------

def error_response(status_code, message, details=None):
    body = ErrorResponse(error=message, details=details).model_dump()
    return JSONResponse(status_code=status_code, content=body)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    # Pydantic rejected the input: list each problem as "field: reason".
    details = []
    for problem in exc.errors():
        field = ".".join(str(part) for part in problem["loc"] if part != "body")
        details.append(f"{field or 'body'}: {problem['msg']}")
    return error_response(422, "Input validation failed.", details)


@app.exception_handler(UnsupportedCategoryError)
async def handle_unsupported_category(request: Request, exc: UnsupportedCategoryError):
    return error_response(400, str(exc), exc.details)


@app.exception_handler(UnknownCropError)
async def handle_unknown_crop(request: Request, exc: UnknownCropError):
    return error_response(400, str(exc), exc.details)


@app.exception_handler(ModelNotAvailableError)
async def handle_model_not_available(request: Request, exc: ModelNotAvailableError):
    return error_response(503, "The required model is not loaded. Check the server log and the models/ folder.")


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception):
    # Details go to the server console only; the client gets a generic message.
    print(f"[ERROR] {request.url.path}: {type(exc).__name__}: {exc}")
    return error_response(500, "An internal error occurred while processing the request.")


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.get("/", response_model=RootResponse, tags=["General"])
def root():
    """Basic application information and the list of endpoints."""
    return RootResponse(
        title="Smart Agriculture Decision Support System for Efficient Cultivation in Hilly Regions",
        version="1.0.0",
        description="Crop recommendation, crop-yield prediction and basic irrigation guidance.",
        endpoints={
            "health": "GET /health",
            "documentation": "GET /docs",
            "crop_recommendation": "POST /api/crop-recommendation",
            "yield_prediction": "POST /api/yield-prediction",
            "irrigation_guidance": "POST /api/irrigation-guidance",
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    """Backend status and which models are loaded (uses the cache, does not reload models)."""
    status = get_load_status()
    return HealthResponse(
        status="healthy" if all(status.values()) else "degraded",
        models_loaded=status,
        selected_yield_model=MODEL_DISPLAY_NAMES[SELECTED_YIELD_MODEL],
    )


@app.post("/api/crop-recommendation", response_model=CropRecommendationResponse,
          responses=ERROR_RESPONSES, tags=["Decision Support"])
def crop_recommendation(request: CropRecommendationRequest):
    """Predicts a suitable crop from soil nutrients (N, P, K), pH, temperature, humidity and rainfall."""
    return predict_crop_recommendation(request)


@app.post("/api/yield-prediction", response_model=YieldPredictionResponse,
          responses=ERROR_RESPONSES, tags=["Decision Support"])
def yield_prediction(request: YieldPredictionRequest):
    """Predicts crop yield in tonnes per hectare with the selected regression model."""
    return predict_crop_yield(request)


@app.post("/api/irrigation-guidance", response_model=IrrigationGuidanceResponse,
          responses=ERROR_RESPONSES, tags=["Decision Support"])
def irrigation_guidance(request: IrrigationGuidanceRequest):
    """Rule-based, indicative irrigation advice (not a schedule or water quantity)."""
    return generate_irrigation_guidance(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
