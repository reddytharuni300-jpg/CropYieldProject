import streamlit as st
import pandas as pd
import joblib
import os

st.title("🌾 Crop Yield Prediction System")

# Check if model exists
if not os.path.exists("crop_yield_model.pkl"):
    st.error("Model file not found! Please run train_model.py first.")
else:
    model = joblib.load("crop_yield_model.pkl")
    
    rainfall = st.number_input("Rainfall (mm)", 0.0)
    temperature = st.number_input("Temperature (°C)", 0.0)
    soil_type = st.selectbox("Soil Type", ["Loamy", "Clay", "Sandy"])

    soil_mapping = {"Clay": 0, "Loamy": 1, "Sandy": 2}
    soil_encoded = soil_mapping[soil_type]

    if st.button("Predict"):
        input_data = pd.DataFrame([[rainfall, temperature, soil_encoded]],
                                  columns=["Rainfall", "Temperature", "Soil_Type"])
        prediction = model.predict(input_data)
        st.success(f"Predicted Yield: {prediction[0]:.2f} tons/hectare")