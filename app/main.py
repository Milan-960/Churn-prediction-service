import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
Addon = Literal["No", "Yes", "No internet service"]
ROOT = Path(__file__).resolve().parent.parent
state = {}


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    tenure: int = Field(5, ge=0, le=100)
    PhoneService: YesNo = "Yes"
    MultipleLines: Literal["No", "Yes", "No phone service"] = "No"
    InternetService: Literal["Fiber optic", "DSL", "No"] = "Fiber optic"
    OnlineSecurity: Addon = "No"
    OnlineBackup: Addon = "No"
    DeviceProtection: Addon = "No"
    TechSupport: Addon = "No"
    StreamingTV: Addon = "No"
    StreamingMovies: Addon = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YesNo = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)",
                           "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(80, ge=0, le=1000)
    TotalCharges: float | None = Field(400, ge=0)


@asynccontextmanager
async def lifespan(app):
    version = (ROOT / "models/current.txt").read_text().strip()
    folder = ROOT / "models" / version
    state["model"] = joblib.load(folder / "model.joblib")
    state["meta"] = json.loads((folder / "metadata.json").read_text())
    yield


app = FastAPI(title="Churn API", version="1.0.0", lifespan=lifespan)


@app.get("/")
def ui():
    return FileResponse(ROOT / "app/static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["meta"]["version"]}


@app.get("/model")
def model_info():
    return state["meta"]


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()]).astype({"TotalCharges": "float"})
    prob = float(state["model"].predict_proba(row)[0, 1])
    meta = state["meta"]
# Effect of each input: how the score changes if it is swapped for a typical value.
    ref = meta["reference"]
    base = customer.model_dump()
    swaps = pd.DataFrame([base | {col: value} for col, value in ref.items()])
    swaps = swaps.astype({"TotalCharges": "float"})
    effects = prob - state["model"].predict_proba(swaps)[:, 1]
    top = sorted(zip(ref, effects), key=lambda x: -abs(x[1]))[:5]
    return {"factors": [{"feature": f, "value": customer.model_dump()[f],
                         "effect": round(float(e), 4)} for f, e in top if abs(e) >= 0.005],
            "threshold": meta["threshold"],
            "churn_probability": round(prob, 4),
            "will_churn": prob >= meta["threshold"],
            "model_version": meta["version"]}
