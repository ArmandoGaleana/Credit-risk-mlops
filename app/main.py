import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

from config import MODEL_PATH  # noqa: E402

app = FastAPI(title="German Credit Risk API", version="1.0.0")

model = joblib.load(MODEL_PATH)


class CreditRiskInput(BaseModel):
    age: int
    sex: str
    job: int
    housing: str
    saving_accounts: str
    checking_account: str
    credit_amount: float
    duration: int
    purpose: str


@app.get("/")
def root():
    return {"message": "German Credit Risk API is running"}


@app.post("/predict")
def predict(data: CreditRiskInput):
    input_df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    return {
        "prediction": int(prediction),
        "risk_label": "bad" if int(prediction) == 1 else "good",
        "probability_bad_risk": round(float(probability), 4),
    }
