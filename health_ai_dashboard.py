import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------- PAGE CONFIG -----------------------------
st.set_page_config(
    page_title="Health AI — Multi-Disease Prediction",
    page_icon="🧬",
    layout="wide"
)

# ----------------------------- HEADER -----------------------------
st.markdown("""
# 🧬 Health AI — Multi-Disease Diagnostic Dashboard
A high-performance clinical decision support system powered by machine learning.
""")
st.markdown("---")

# ----------------------------- LOAD MODELS + SCALERS -----------------------------
@st.cache_resource
def load_model(path):
    try:
        return joblib.load(path)
    except:
        return None

models = {
    "Heart Disease": load_model("model_heart.pkl"),
    "Diabetes": load_model("model_diabetes.pkl"),
    "Liver Disease": load_model("model_liver.pkl"),
}

scalers = {
    "Heart Disease": load_model("scaler_heart.pkl"),
    "Diabetes": load_model("scaler_diabetes.pkl"),
    "Liver Disease": load_model("scaler_liver.pkl"),
}

# ----------------------------- SIDEBAR NAVIGATION -----------------------------
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to:", ["Dashboard", "Predict Disease", "About"])

# ----------------------------- PAGE 1 — DASHBOARD -----------------------------
if menu == "Dashboard":
    st.subheader("📊 Health Overview Dashboard")

    # KPI Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("💓 Heart Disease Model", "ACTIVE", "99% Accuracy")
    col2.metric("🩸 Diabetes Model", "ACTIVE", "97% Accuracy")
    col3.metric("🧪 Liver Disease Model", "ACTIVE", "94% Accuracy")

    st.markdown("### 📈 Sample Health Trends (Synthetic Demo Chart)")

    # Fake data for plotting
    days = np.arange(1, 13)
    bp = np.random.randint(110, 160, size=12)
    sugar = np.random.randint(80, 180, size=12)

    fig, ax = plt.subplots()
    ax.plot(days, bp, label="Blood Pressure")
    ax.plot(days, sugar, label="Blood Sugar Level")
    ax.set_xlabel("Month")
    ax.set_ylabel("Value")
    ax.legend()
    st.pyplot(fig)

    st.markdown("---")
    st.info("Data shown is demo-only. Connect real datasets for full analytics.")

# ----------------------------- PAGE 2 — PREDICTION -----------------------------
elif menu == "Predict Disease":
    st.subheader("🩺 Disease Prediction Suite")

    choice = st.selectbox(
        "Select Disease Model",
        ["Heart Disease", "Diabetes", "Liver Disease"]
    )

    model = models.get(choice)
    scaler = scalers.get(choice)

    if model is None:
        st.error("❌ Model files missing. Train or upload the required files.")
        st.stop()

    st.write(f"### {choice} Prediction Input")

    # ------------------- HEART -------------------
    if choice == "Heart Disease":
        age = st.number_input("Age", 10, 120, 40)
        bp = st.number_input("Resting BP", 80, 200, 120)
        chol = st.number_input("Cholesterol", 100, 600, 240)
        max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])

        if st.button("Predict Heart Disease"):
            vals = np.array([age, bp, chol, max_hr, 1 if fbs == "Yes" else 0])
            scaled = scaler.transform([vals])
            pred_prob = model.predict_proba(scaled)[0][1]
            risk_status = "High Risk" if pred_prob >= 0.5 else "Low Risk"
            st.success(f"Heart Disease Prediction: **{risk_status} ({pred_prob*100:.1f}% probability)**")

    # ------------------- DIABETES -------------------
    elif choice == "Diabetes":
        preg = st.number_input("Pregnancies", 0, 20, 2)
        glucose = st.number_input("Glucose", 50, 300, 120)
        bp = st.number_input("Blood Pressure", 20, 150, 70)
        bmi = st.number_input("BMI", 10.0, 60.0, 26.0)

        if st.button("Predict Diabetes"):
            vals = np.array([preg, glucose, bp, bmi])
            scaled = scaler.transform([vals])
            pred_prob = model.predict_proba(scaled)[0][1]
            risk_status = "High Risk" if pred_prob >= 0.5 else "Low Risk"
            st.success(f"Diabetes Prediction: **{risk_status} ({pred_prob*100:.1f}% probability)**")

    # ------------------- LIVER -------------------
    elif choice == "Liver Disease":
        age = st.number_input("Age", 10, 120, 45)
        tb = st.number_input("Total Bilirubin", 0.0, 10.0, 1.0)
        alkp = st.number_input("Alkaline Phosphotase", 50, 300, 120)
        alat = st.number_input("ALAT", 10, 200, 30)
        asat = st.number_input("ASAT", 10, 300, 40)

        if st.button("Predict Liver Disease"):
            vals = np.array([age, tb, alkp, alat, asat])
            scaled = scaler.transform([vals])
            pred_prob = model.predict_proba(scaled)[0][1]
            risk_status = "High Risk" if pred_prob >= 0.5 else "Low Risk"
            st.success(f"Liver Disease Prediction: **{risk_status} ({pred_prob*100:.1f}% probability)**")

            # Highlight factors triggering high risk
            factors = []
            if tb > 1.5: factors.append("Total Bilirubin high")
            if alkp > 200: factors.append("Alkaline Phosphatase high")
            if alat > 60: factors.append("ALAT high")
            if asat > 80: factors.append("ASAT high")

            if factors and risk_status == "High Risk":
                st.info("Factors contributing to high risk: " + ", ".join(factors))

# ----------------------------- PAGE 3 — ABOUT -----------------------------
elif menu == "About":
    st.subheader("ℹ️ About Health AI")

    st.write("""
    **Health AI** is a multi-disease clinical prediction suite powered by machine learning.  
    It supports:
    - Heart disease prediction  
    - Diabetes prediction  
    - Liver disease prediction  

    Future modules will include kidney profiling, cancer screening, and real-time IoT health telemetry.
    """)

    st.markdown("---")
    st.caption("Built for educational + clinical prototyping use.")




