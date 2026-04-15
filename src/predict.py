import joblib
import pandas as pd

from config import MODEL_PATH

print("Iniciando predict.py...")


def load_model():
    print("Cargando modelo...")
    return joblib.load(MODEL_PATH)


def make_prediction(input_data: dict):
    model = load_model()
    df = pd.DataFrame([input_data])

    print("Generando predicción...")
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "risk_label": "bad" if int(prediction) == 1 else "good",
        "probability_bad_risk": round(float(probability), 4),
    }


if __name__ == "__main__":
    sample_input = {
        "age": 35,
        "sex": "male",
        "job": 2,
        "housing": "own",
        "saving_accounts": "little",
        "checking_account": "moderate",
        "credit_amount": 5000,
        "duration": 24,
        "purpose": "car",
    }

    result = make_prediction(sample_input)
    print("Resultado:")
    print(result)
