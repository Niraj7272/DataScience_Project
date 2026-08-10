import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title = "Employee Salary prediction",
    page_icon= "💼",
    layout="centered"
)

# --------------------------------------------------
# MODEL PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "notebook" / "salary_model.pkl"

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        st.error(
            "salary_model.pkl not found."
            "Please run the notebook/model training first."
        )

        st.stop()

    return joblib.load(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# GET CATEGORIES FROM TRAINED ENCODER
# --------------------------------------------------

def get_categories(column_name):

    preprocessor = model.named_steps["preprocessor"]

    encoder = preprocessor.named_transformers_["cat"]

    categorical_columns = [
        'experience_level',
        'employment_type',
        'job_title',
        'employee_residence',
        'company_location',
        'company_size'
    ]

    index = categorical_columns.index(column_name)

    return list(
        encoder.categories_[index]
    )

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("💼 Employee Salary Prediction")
st.write(
    "Predict employee salary in USD using "
    "machine learning."
)

st.divider()

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Enter Employee Information")


col1, col2 = st.columns(2)


# --------------------------------------------------
# NUMERIC INPUTS
# --------------------------------------------------

with col1:

    work_year = st.number_input(
        "Work Year",
        min_value=2020,
        max_value=2025,
        value=2023,
        step=1
    )

    remote_ratio = st.selectbox(
        "Remote Ratio",
        [0, 50, 100]
    )

# --------------------------------------------------
# CATEGORICAL INPUTS
# --------------------------------------------------

with col2:

    experience_level = st.selectbox(
        "Experience Level",
        get_categories(
            "experience_level"
        )
    )

    employment_type = st.selectbox(
        "Employment Type",
        get_categories(
            "employment_type"
        )
    )

job_title = st.selectbox(
    "Job Title",
    get_categories(
        "job_title"
    )
)


employee_residence = st.selectbox(
    "Employee Residence",
    get_categories(
        "employee_residence"
    )
)


company_location = st.selectbox(
    "Company Location",
    get_categories(
        "company_location"
    )
)

company_size = st.selectbox(
    "Company Size",
    get_categories(
        "company_size"
    )
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "Predict Salary",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame({

        'work_year': [
            work_year
        ],

        'experience_level': [
            experience_level
        ],

        'employment_type': [
            employment_type
        ],

        'job_title': [
            job_title
        ],

         'employee_residence': [
            employee_residence
        ],

        'remote_ratio': [
            remote_ratio
        ],

        'company_location': [
            company_location
        ],

        'company_size': [
            company_size
        ]
    })

    prediction = model.predict(
        input_data
    )[0]


    # --------------------------------------------------
    # DISPLAY RESULT
    # --------------------------------------------------

    st.success(
        f"Estimated Salary: ${prediction:,.2f}"
    )

    st.metric(
        "Predicted Annual Salary",
        f"${prediction:,.2f}"
    )