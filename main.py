import streamlit as st
import pandas as pd
import joblib
import numpy as np


# 1. Load the trained model
# Using @st.cache_resource ensures the model only loads once, keeping the app fast
@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.pkl")


model = load_model()

# 2. Build the App UI
st.title("🩺 AI Clinical Lab: Diabetes Risk Predictor")
st.write("Enter the patient's vitals below to generate a real-time risk assessment.")

# 3. Create input fields for the medical data
# We use columns to make the UI look cleaner
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Number of Pregnancies", min_value=0, max_value=20, value=0
    )
    glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input(
        "Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70
    )
    skin_thickness = st.number_input(
        "Skin Thickness (mm)", min_value=0, max_value=100, value=20
    )

with col2:
    insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=79)
    bmi = st.number_input(
        "BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f"
    )
    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5,
        format="%.3f",
    )
    age = st.number_input("Age", min_value=1, max_value=120, value=33)

# 4. The Prediction Button
if st.button("Generate Diagnosis"):
    # Format the inputs into a 2D array exactly how the model expects it
    patient_data = np.array(
        [
            [
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                diabetes_pedigree,
                age,
            ]
        ]
    )

    # Run the prediction
    prediction = model.predict(patient_data)
    probability = (
        model.predict_proba(patient_data)[0][1] * 100
    )  # Get probability of class 1 (Diabetic)

    # 5. Display the Results
    st.divider()
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk of Diabetes detected.**")
        st.write(f"The model is {probability:.1f}% confident in this assessment.")
    else:
        st.success(f"✅ **Low Risk. Patient appears healthy.**")
        st.write(f"The model estimates a {probability:.1f}% chance of diabetes.")
