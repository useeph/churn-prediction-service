"""FastAPI service exposing the trained churn model."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from churn.features import FEATURES, clean

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
META_PATH = MODEL_PATH.with_name("metadata.json")

YesNo = Literal["Yes", "No"]
YesNoNoPhone = Literal["Yes", "No", "No phone service"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """Raw customer record, using the same field names/values as the Telco CSV."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 1,
        "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85, "TotalCharges": 29.85}})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: YesNoNoPhone
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0, description="Blank/None allowed for new customers")


class Prediction(BaseModel):
    churn_probability: float
    churn: bool
    label: Literal["churn", "stay"]


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


state: dict = {}


def load_model() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `make train` first.")
    state["model"] = joblib.load(MODEL_PATH)
    state["meta"] = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    state["threshold"] = float(state["meta"].get("threshold", 0.5))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Churn Prediction Service", version="1.0.0", lifespan=lifespan)


def _predict(customers: list[Customer]) -> list[Prediction]:
    df = pd.DataFrame([c.model_dump() for c in customers])
    df["TotalCharges"] = df["TotalCharges"].astype(object).where(df["TotalCharges"].notna(), " ")
    X = clean(df)[FEATURES]
    proba = state["model"].predict_proba(X)[:, 1]
    thr = state["threshold"]
    return [Prediction(churn_probability=round(float(p), 4), churn=bool(p >= thr),
                       label="churn" if p >= thr else "stay") for p in proba]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state,
            "model": state.get("meta", {}).get("best_model"), "threshold": state.get("threshold")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    return _predict([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> BatchResponse:
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    return BatchResponse(predictions=_predict(req.customers))
