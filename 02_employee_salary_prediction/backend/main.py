from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# APP
# --------------------------------------------------

app = FastAPI(
    title="Employee Salary Prediction API",
    description="Machine Learning API for employee salary prediction",
    version="1.0"
)

# --------------------------------------------------
# MODEL PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "notebook" / "salary_model.pkl"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:

    model = joblib.load(
        MODEL_PATH
    )

except Exception:

    model = None


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class EmployeeData(BaseModel):

    work_year: int = Field(
        ...,
        description="Year of employment"
    )

    experience_level: str

    employment_type: str

    job_title: str

    employee_residence: str

    remote_ratio: int = Field(
        ...,
        ge=0,
        le=100
    )
    company_location: str

    company_size: str

# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Employee Salary Prediction API",
        "status": "running"
    }

# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded":
            model is not None
    }

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict_salary(
    employee: EmployeeData
):

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Model is not loaded."
        )

    input_data = pd.DataFrame({

        'work_year': [
            employee.work_year
        ],

        'experience_level': [
            employee.experience_level
        ],

        'employment_type': [
            employee.employment_type
        ],

        'job_title': [
            employee.job_title
        ],

        'employee_residence': [
            employee.employee_residence
        ],

        'remote_ratio': [
            employee.remote_ratio
        ],

        'company_location': [
            employee.company_location
        ],

        'company_size': [
            employee.company_size
        ]

    })

    prediction = model.predict(
        input_data
    )[0]


    return {

        "predicted_salary_usd":
            round(
                float(prediction),
                2
            )

    }