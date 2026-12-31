import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "churn_model.pkl"
METADATA_PATH = ROOT / "model" / "metadata.json"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")

model = None
metadata = {}


@app.on_event("startup")
def load_artifacts():
    global model, metadata
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, strict=True)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_label: str
    churn_probability: float
    risk_level: str


def risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


@app.get("/")
def root():
    return {
        "name": "Telco Churn Prediction API",
        "version": "1.0.0",
        "endpoints": ["/health", "/predict", "/docs"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: Customer):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    data = customer.model_dump()
    data["TotalChargesPerTenure"] = data["TotalCharges"] / (data["tenure"] + 1)
    data["ServiceCount"] = sum(1 for c in SERVICE_COLS if data.get(c) == "Yes")

    feature_cols = metadata.get("all_feature_columns") or list(data.keys())
    row = {col: data[col] for col in feature_cols}
    df = pd.DataFrame([row])

    try:
        proba = float(model.predict_proba(df)[0][1])
        pred = int(model.predict(df)[0])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    return PredictionResponse(
        churn_prediction=pred,
        churn_label="Yes" if pred == 1 else "No",
        churn_probability=round(proba, 4),
        risk_level=risk_level(proba),
    )
