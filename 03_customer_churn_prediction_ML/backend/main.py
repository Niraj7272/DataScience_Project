from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pathlib import Path
import joblib


# =========================
# FastAPI App
# =========================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn using Logistic Regression",
    version="1.0.0"
)


# =========================
# Load Trained Model
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

model_path = BASE_DIR / "models" / "customer_churn_logistic_model.pkl"

model = joblib.load(model_path)


# =========================
# Input Data Schema
# =========================

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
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
    MonthlyCharges: float
    TotalCharges: float


# =========================
# Home Route
# =========================

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


# =========================
# Prediction Route
# =========================

@app.post("/predict")
def predict_churn(customer: Customer):

    # Convert input data into DataFrame
    input_data = pd.DataFrame([
        customer.model_dump()
    ])

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Get churn probability
    probability = model.predict_proba(input_data)[0][1]

    # Convert prediction into readable result
    if prediction == 1:
        result = "Customer is likely to churn"
    else:
        result = "Customer is likely to stay"

    return {
        "prediction": int(prediction),
        "result": result,
        "churn_probability": round(float(probability), 4),
        "churn_probability_percent": round(
            float(probability) * 100,
            2
        )
    }