import streamlit as st
from PIL import Image
import joblib
import numpy as np

st.title("Obesity Prediction")
st.header('Data Analysis')
st.subheader('Data Description')
st.write('Obesity represents a chronic disease characterized by excessive body fat that poses a risk to health')
st.image(Image.open('obesity.jpeg'))

# USER INPUT
Age = st.number_input("Enter Age", min_value=1, max_value=120)

# ---- FIXED GENDER ENCODING ----
Gender = st.selectbox("Gender", ["Male", "Female"])
gender_value = 1 if Gender == "Male" else 0      # Converts to numeric

Height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0)
Weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0)

# Load model & scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# BMI Calculation
if Height > 0:
    BMI = Weight / ((Height / 100) ** 2)
else:
    BMI = 0

st.write(f"Calculated BMI: *{BMI:.2f}*")

PhysicalActivityLevel = st.radio(
    "Select Physical Activity Level",
    (1, 2, 3, 4),
    horizontal=True
)

# PREDICTION
if st.button("Predict"):
    try:
        # ---- FIXED: MAKE SURE ALL VALUES ARE NUMERIC ----
        input_features = np.array([
            [Age, gender_value, Height, Weight, BMI, PhysicalActivityLevel]
        ], dtype=float)

        # Scaling
        scaled_input = scaler.transform(input_features)

        # Model prediction
        prediction = model.predict(scaled_input)
        final_pred = prediction[0]

        # BMI CATEGORY
        if BMI < 18.5:
            category = "Underweight"
        elif BMI < 24.9:
            category = "Normal weight"
        elif BMI < 29.9:
            category = "Overweight"
        else:
            category = "Obese"

       
        st.info(f"Obesity Category: {category}")

    except Exception as e:
        st.error(f"Error occurred: {e}")
