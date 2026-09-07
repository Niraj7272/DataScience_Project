import streamlit as st
import requests


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗"
)


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🚗 Used Car Price Predictor")

st.write(
    "Enter the details of your car to predict its estimated price."
)


# --------------------------------------------------
# Car Details
# --------------------------------------------------

make = st.selectbox(
    "Make",
    [
        "Volkswagen",
        "Audi",
        "BMW",
        "Mercedes",
        "Toyota",
        "Honda",
        "Ford",
        "Vauxhall",
        "Nissan"
    ]
)


car_model = st.selectbox(
    "Car Model",
    [
        "Golf",
        "Polo",
        "Passat",
        "Tiguan",
        "A3",
        "A4",
        "3 Series",
        "C-Class",
        "Corolla",
        "Civic"
    ]
)


year = st.number_input(
    "Year",
    min_value=1901,
    max_value=2026,
    value=2018
)


transmission = st.selectbox(
    "Transmission",
    [
        "Manual",
        "Automatic",
        "Semi-Auto"
    ]
)


mileage = st.number_input(
    "Mileage",
    min_value=0.0,
    value=30000.0
)


fuel_type = st.selectbox(
    "Fuel Type",
    [
        "Petrol",
        "Diesel",
        "Hybrid",
        "Electric"
    ]
)


tax = st.number_input(
    "Tax",
    min_value=0.0,
    value=150.0
)


mpg = st.number_input(
    "MPG",
    min_value=0.0,
    value=45.0
)


engine_size = st.number_input(
    "Engine Size",
    min_value=0.0,
    value=1.4
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if st.button("Predict Price"):

    # Data sent to FastAPI
    data = {
        "model": car_model,
        "year": year,
        "transmission": transmission,
        "mileage": mileage,
        "fuelType": fuel_type,
        "tax": tax,
        "mpg": mpg,
        "engineSize": engine_size,
        "Make": make
    }

    try:

        # Send data to FastAPI
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=data
        )

        # If prediction is successful
        if response.status_code == 200:

            result = response.json()

            st.success(
                f"Estimated Price: £{result['predicted_price']:,.2f}"
            )

        # If FastAPI returns an error
        else:

            st.error(
                f"API Error: {response.text}"
            )

    # If FastAPI is not running
    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to FastAPI. "
            "Make sure the backend is running."
        )