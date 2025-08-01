import streamlit as st
import joblib
import pandas as pd

# Load model, scaler, and feature list
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.title("❤️ Heart Disease Prediction App")

# Collect user input
age = st.number_input("Age", 1, 120, 30)
sex = st.selectbox("Sex", ["M", "F"])
cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.number_input("Resting Blood Pressure", 0, 200, 120)
chol = st.number_input("Cholesterol", 0, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
rest_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Max Heart Rate Achieved", 0, 250, 150)
ex_angina = st.selectbox("Exercise Induced Angina", ["N", "Y"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# Manual one-hot encoding
input_dict = {
    "Age": age,
    "RestingBP": resting_bp,
    "Cholesterol": chol,
    "FastingBS": fbs,
    "MaxHR": max_hr,
    "Oldpeak": oldpeak,
    "Sex_M": 1 if sex == "M" else 0,
    "ChestPainType_ASY": 1 if cp == "ASY" else 0,
    "ChestPainType_NAP": 1 if cp == "NAP" else 0,
    "ChestPainType_TA": 1 if cp == "TA" else 0,
    "RestingECG_Normal": 1 if rest_ecg == "Normal" else 0,
    "RestingECG_ST": 1 if rest_ecg == "ST" else 0,
    "ExerciseAngina_Y": 1 if ex_angina == "Y" else 0,
    "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
    "ST_Slope_Up": 1 if st_slope == "Up" else 0,
}

# Create input DataFrame
input_df = pd.DataFrame([input_dict])

# Ensure all expected features exist
for col in features:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[features]  # Reorder columns to match training

# Scale and predict
scaled_input = scaler.transform(input_df)
prediction = model.predict(scaled_input)

if st.button("Predict"):
    if prediction[0] == 1:
        st.error("⚠️ High risk of Heart Disease")
    else:
        st.success("✅ Low risk of Heart Disease")
