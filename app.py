import streamlit as st
import joblib
import numpy as np
import os
import matplotlib.pyplot as plt

# ============================================================
# ⚙️ PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Heart Disease Prediction Portal 💓",
    page_icon="💓",
    layout="wide"
)

# ============================================================
# 🎨 CUSTOM CSS
# ============================================================
st.markdown("""
    <style>
        .main {
            background-color: #ffffff;
            padding: 2rem;
            border-radius: 15px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }
        h1, h2, h3 {
            color: #d63384;
        }
        .sidebar .sidebar-content {
            width: 320px !important;
            background-color: #f8f9fa;
            padding-right: 15px;
        }
        .stButton button {
            background-color: #d63384;
            color: white;
            border-radius: 10px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            border: none;
            transition: 0.3s;
        }
        .stButton button:hover {
            background-color: #a61e6d;
        }
        .success-box {
            background-color: #d1e7dd;
            border-left: 6px solid #0f5132;
            padding: 15px;
            border-radius: 10px;
        }
        .error-box {
            background-color: #f8d7da;
            border-left: 6px solid #842029;
            padding: 15px;
            border-radius: 10px;
        }
        .warning-box {
            background-color: #fff3cd;
            border-left: 6px solid #856404;
            padding: 15px;
            border-radius: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# 🧠 LOAD MODEL & SCALER
# ============================================================
st.write("📁 Current Working Directory:", os.getcwd())

if not os.path.exists("heart_model.pkl"):
    st.error("❌ heart_model.pkl NOT FOUND in current folder.")
if not os.path.exists("scaler.pkl"):
    st.error("❌ scaler.pkl NOT FOUND in current folder.")

try:
    model = joblib.load("heart_model.pkl")
    scaler = joblib.load("scaler.pkl")
    st.success("✅ Model and Scaler loaded successfully!")
except Exception as e:
    st.error(f"⚠️ Error loading model or scaler: {e}")
    st.stop()

# ============================================================
# 🩺 HEADER
# ============================================================
st.title("💓 Cloud-Based Heart Disease Prediction Portal")
st.markdown("#### *Powered by Machine Learning, hosted on AWS EC2*")
st.markdown("---")

# ============================================================
# 🧍‍♀️ SIDEBAR: PATIENT DETAILS
# ============================================================
st.sidebar.header("🩺 Enter Patient Details")

age = st.sidebar.number_input("Age", 1, 120, 45)
sex = st.sidebar.selectbox("Sex", ("Male", "Female"))
cp = st.sidebar.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.sidebar.number_input("Resting BP (mm Hg)", 80, 200, 120)
chol = st.sidebar.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.sidebar.selectbox("Resting ECG (0–2)", [0, 1, 2])
thalach = st.sidebar.number_input("Max Heart Rate Achieved", 60, 250, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.sidebar.number_input("Oldpeak (ST depression)", 0.0, 10.0, 1.0)
slope = st.sidebar.selectbox("Slope (0–2)", [0, 1, 2])
ca = st.sidebar.selectbox("Major Vessels (0–3)", [0, 1, 2, 3])
thal = st.sidebar.selectbox("Thalassemia (0–3)", [0, 1, 2, 3])

# ============================================================
# 🧾 MODEL OVERVIEW + IMAGE
# ============================================================
col1, col2 = st.columns([1, 1])

with col1:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/2966/2966486.png",
        width=280,
        caption="Your Health, Our Priority"
    )

with col2:
    st.subheader("🧬 Model Overview")
    st.markdown("""
        - Algorithm: **Random Forest Classifier**  
        - Dataset: UCI Heart Disease Dataset  
        - Accuracy: **~82% (Retrained)**  
        - Deployed on: **AWS EC2 (Ubuntu + Streamlit)**  
    """)
    st.markdown("---")

if st.button("🔍 Predict Heart Disease Risk"):
    user_data = np.array([[
        age,
        1 if sex == "Male" else 0,
        cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]])
    user_data_scaled = scaler.transform(user_data)

    proba = model.predict_proba(user_data_scaled)[0]
    prob_no_disease = round(proba[0], 3)
    prob_disease = round(proba[1], 3)

    st.markdown("---")
    st.subheader("📊 Prediction Confidence")
    st.progress(float(prob_disease))
    st.write(f"**Heart Disease Probability:** {prob_disease*100:.2f}%")
    st.write(f"**No Disease Probability:** {prob_no_disease*100:.2f}%")

    # --- BAR CHART ---
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["No Disease", "Heart Disease"], [prob_no_disease, prob_disease],
           color=["#2ecc71", "#e74c3c"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    for i, val in enumerate([prob_no_disease, prob_disease]):
        ax.text(i, val + 0.02, f"{val*100:.1f}%", ha='center', fontweight='bold')
    st.pyplot(fig)

    # --- INTERPRETATION ---
    if prob_disease >= 0.6:
        st.markdown(
            '<div class="error-box"><h3>💔 High Risk of Heart Disease Detected</h3>'
            '<p>Please consult a cardiologist for detailed evaluation.</p></div>',
            unsafe_allow_html=True)
    elif 0.45 <= prob_disease < 0.6:
        st.markdown(
            '<div class="warning-box"><h3>⚠️ Borderline Risk</h3>'
            '<p>Consider lifestyle adjustments and regular screening.</p></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="success-box"><h3>❤️ No Signs of Heart Disease Detected</h3>'
            '<p>Maintain your healthy habits and periodic check-ups!</p></div>',
            unsafe_allow_html=True)


# ============================================================
# 🧾 FOOTER
# ============================================================
st.markdown("---")
st.caption("Developed by Siddharth Sanjeev Panda & Komolika Chakraborty | © 2025 AWS Cloud Project")
