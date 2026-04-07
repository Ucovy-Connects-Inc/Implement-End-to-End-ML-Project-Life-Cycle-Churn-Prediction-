from pathlib import Path
from typing import Dict, List
import logging
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
LOG_PATH = ROOT / "logs" / "api_requests.log"

# Configure basic file logging for local monitoring.
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="ML Lifecycle Project API", version="1.0.0")
model = joblib.load(MODEL_PATH)

FEATURES: List[str] = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
    "mean fractal dimension", "radius error", "texture error", "perimeter error",
    "area error", "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error", "worst radius",
    "worst texture", "worst perimeter", "worst area", "worst smoothness",
    "worst compactness", "worst concavity", "worst concave points", "worst symmetry",
    "worst fractal dimension"
]


class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Feature dictionary for one tumor sample")


@app.get("/health")
def health() -> dict:
    # Simple health check endpoint for local verification.
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict:
    # Convert the incoming payload into a one-row DataFrame in the correct feature order.
    row = {feature: payload.features[feature] for feature in FEATURES}
    df = pd.DataFrame([row])
    pred = int(model.predict(df)[0])
    prob_benign = float(model.predict_proba(df)[0][1])
    label = "benign" if pred == 1 else "malignant"

    logger.info("prediction_made label=%s prob_benign=%.4f", label, prob_benign)

    return {
        "prediction_numeric": pred,
        "prediction_label": label,
        "probability_benign": round(prob_benign, 6),
        "probability_malignant": round(1 - prob_benign, 6),
    }
