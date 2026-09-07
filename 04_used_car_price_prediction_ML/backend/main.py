from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(
    title="Used Car Price Prediction API",
    description="API for predicting used car prices",
    version="1.0"
)

# Model path
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "car_price_model.pkl"

# Load model
model = joblib.load(MODEL_PATH)


# Input schema
class CarInput(BaseModel):
    model: str
    year: int
    transmission: str
    mileage: float
    fuelType: str
    tax: float
    mpg: float
    engineSize: float
    Make: str


@app.get("/")
def home():
    return {
        "message": "Used Car Price Prediction API is running"
    }


@app.post("/predict")
def predict_price(car: CarInput):

    # Create DataFrame from user input
    data = pd.DataFrame([{
        "model": car.model,
        "year": car.year,
        "transmission": car.transmission,
        "mileage": car.mileage,
        "fuelType": car.fuelType,
        "tax": car.tax,
        "mpg": car.mpg,
        "engineSize": car.engineSize,
        "Make": car.Make
    }])

    # --------------------------------
    # Feature Engineering
    # --------------------------------

    CURRENT_YEAR = 2026

    data["vehicle_age"] = CURRENT_YEAR - data["year"]

    data["mileage_per_year"] = (
        data["mileage"] /
        data["vehicle_age"].replace(0, 1)
    )

    # --------------------------------
    # Prediction
    # --------------------------------

    prediction = model.predict(data)[0]

    return {
        "predicted_price": round(float(prediction), 2)
    }
