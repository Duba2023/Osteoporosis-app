import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from groq import Groq
#from dotenv import load_dotenv

# ===============================
# LOAD ENV VARIABLES
# ===============================
#load_dotenv()
api_key = st.secrets.get("GROQ_API_KEY", None)


# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Osteoporosis Risk Assessment",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# LOAD MODEL & SCALER
# ===============================
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("best_osteoporosis_model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_model_and_scaler()

# ===============================
# FEATURE ORDER
# ===============================
FEATURE_ORDER = [
    'Age', 'Hormonal Changes', 'Family History', 'Body Weight',
    'Calcium Intake', 'Vitamin D Intake', 'Physical Activity', 'Smoking',
    'Prior Fractures', 'Gender_Female', 'Gender_Male',
    'Medications_Corticosteroids', 'Medications_Unknown',
    'Medical Conditions_Hyperthyroidism',
    'Medical Conditions_Rheumatoid Arthritis',
    'Medical Conditions_Unknown',
    'Alcohol Consumption_Moderate',
    'Alcohol Consumption_Unknown'
]

# ===============================
# HEADER
# ===============================
st.markdown("<h1 style='text-align:center'>🦴 Osteoporosis Risk Assessment</h1>", unsafe_allow_html=True)

# ===============================
# TABS
# ===============================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Input",
    "📊 Results",
    "📤 Batch CSV",
    "ℹ️ About",
    "🤖 AI Assistant"
])

# ===============================
# SIDEBAR INPUT
# ===============================
st.sidebar.header("📝 User Input")

age = st.sidebar.slider("Age", 18, 90, 55)
gender = st.sidebar.radio("Gender", ["Female", "Male"])
hormonal = st.sidebar.radio("Hormonal Changes", ["Normal", "Postmenopausal"])
family = st.sidebar.radio("Family History", ["No", "Yes"])
fracture = st.sidebar.radio("Prior Fractures", ["No", "Yes"])
smoking = st.sidebar.radio("Smoking", ["No", "Yes"])

input_df = pd.DataFrame({
    'Age': [age],
    'Hormonal Changes': [1 if hormonal == "Postmenopausal" else 0],
    'Family History': [1 if family == "Yes" else 0],
    'Body Weight': [1],  # Default Normal
    'Calcium Intake': [800],
    'Vitamin D Intake': [600],
    'Physical Activity': [3],
    'Smoking': [1 if smoking == "Yes" else 0],
    'Prior Fractures': [1 if fracture == "Yes" else 0],
    'Gender_Female': [1 if gender == "Female" else 0],
    'Gender_Male': [1 if gender == "Male" else 0],
    'Medications_Corticosteroids': [0],
    'Medications_Unknown': [1],
    'Medical Conditions_Hyperthyroidism': [0],
    'Medical Conditions_Rheumatoid Arthritis': [0],
    'Medical Conditions_Unknown': [1],
    'Alcohol Consumption_Moderate': [0],
    'Alcohol Consumption_Unknown': [1]
})[FEATURE_ORDER]

# ===============================
# INPUT TAB WITH BUTTON
# ===============================
with tab1:
    st.subheader("📋 Input Data")
    st.dataframe(input_df, use_container_width=True)

    # Button inside Input tab
    if st.button("🩺 Analyze Results / Make Prediction"):
        X = scaler.transform(input_df)
        st.session_state.prediction = model.predict(X)[0]
        st.session_state.proba = model.predict_proba(X)[0][1]

    # Show results below button if prediction exists
    if st.session_state.get("prediction") is not None:
        risk = "High Risk" if st.session_state.prediction == 1 else "Low Risk"
        st.success(f"Risk Level: **{risk}**")
        st.info(f"High Risk Probability: **{st.session_state.proba*100:.2f}%**")

# ===============================
# RESULTS TAB (AUTO-UPDATE)
# ===============================
with tab2:
    st.subheader("📊 Prediction Results")
    if st.session_state.get("prediction") is not None:
        risk = "High Risk" if st.session_state.prediction == 1 else "Low Risk"
        st.success(f"Risk Level: **{risk}**")
        st.info(f"High Risk Probability: **{st.session_state.proba*100:.2f}%**")
    else:
        st.info("Click **Analyze Results / Make Prediction** in the Input tab to view results.")

# ===============================
# BATCH CSV TAB
# ===============================
with tab3:
    st.subheader("📤 Batch Prediction")
    uploaded = st.file_uploader("Upload CSV", type="csv")
    
    if uploaded:
        try:
            raw = pd.read_csv(uploaded)
            
            # ---------------- Auto-fill missing categorical values ----------------
            raw.fillna({
                "Medications": "Unknown",
                "Medical Conditions": "Other",
                "Alcohol Consumption": "Unknown"
            }, inplace=True)

            # ---------------- Coerce numeric safely ----------------
            for col in ["Age", "Calcium Intake", "Vitamin D Intake", "Physical Activity"]:
                if col not in raw.columns:
                    st.error(f"Missing column: {col}")
                    st.stop()
                raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0)  # Fallback 0

            # ---------------- Encoding ----------------
            raw["Body Weight"] = raw["Body Weight"].map(
                {"Underweight": 0, "Normal": 1, "Overweight": 2}
            ).fillna(1)

            raw["Gender_Female"] = (raw["Gender"] == "Female").astype(int)
            raw["Gender_Male"] = (raw["Gender"] == "Male").astype(int)

            raw["Hormonal Changes"] = raw["Hormonal Changes"].map(
                {"Normal": 0, "Postmenopausal": 1}
            ).fillna(0)
            raw["Family History"] = raw["Family History"].map({"No": 0, "Yes": 1}).fillna(0)
            raw["Smoking"] = raw["Smoking"].map({"No": 0, "Yes": 1}).fillna(0)
            raw["Prior Fractures"] = raw["Prior Fractures"].map({"No": 0, "Yes": 1}).fillna(0)

            raw["Medications_Corticosteroids"] = (raw["Medications"] == "Corticosteroids").astype(int)
            raw["Medications_Unknown"] = (raw["Medications"] == "Unknown").astype(int)

            raw["Medical Conditions_Hyperthyroidism"] = (raw["Medical Conditions"] == "Hyperthyroidism").astype(int)
            raw["Medical Conditions_Rheumatoid Arthritis"] = (raw["Medical Conditions"] == "Rheumatoid Arthritis").astype(int)
            raw["Medical Conditions_Unknown"] = (raw["Medical Conditions"] == "Other").astype(int)

            raw["Alcohol Consumption_Moderate"] = (raw["Alcohol Consumption"] == "Moderate").astype(int)
            raw["Alcohol Consumption_Unknown"] = (raw["Alcohol Consumption"] == "Unknown").astype(int)

            Xb = raw[FEATURE_ORDER]
            Xb_scaled = scaler.transform(Xb)

            preds = model.predict(Xb_scaled)
            probs = model.predict_proba(Xb_scaled)[:, 1]

            raw["Risk Level"] = np.where(preds == 1, "High Risk", "Low Risk")
            raw["High Risk Probability (%)"] = (probs * 100).round(2)

            st.success("Batch prediction completed")
            st.dataframe(raw, use_container_width=True)

        except Exception as e:
            st.error(f"❌ {e}")

# ===============================
# ABOUT TAB
# ===============================
with tab4:
    st.info("Educational tool only. Not a medical diagnosis.")

# ===============================
# AI ASSISTANT TAB
# ===============================
with tab5:
    st.subheader("🤖 AI Assistant")
    if api_key:
        msg = st.chat_input("Ask a general question")
        if msg:
            client = Groq(api_key=api_key)
            res = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": msg}]
            )
            st.markdown(res.choices[0].message.content)
    else:
        st.warning("Groq API key not configured.")
