import streamlit as st
import pandas as pd
import joblib
from typing import Dict, Any
import numpy as np
import base64

# ============================================
# Load model
# ============================================
model = joblib.load("risk_model.pkl")
expected_columns = model.named_steps["preprocess"].feature_names_in_

# ============================================
# Sidebar Navigation + Theme Switch
# ============================================
st.sidebar.title("🔍 Navigation")

page = st.sidebar.radio(
    "Go to:",
    ["Prediction", "Model Info", "Download Report"],
)

mode = st.sidebar.radio("Theme Mode:", ["🌞 Light Mode", "🌙 Dark Mode"])

if mode == "🌙 Dark Mode":
    st.markdown(
        """
        <style>
        body, .stApp { background-color: #1e1e1e; color: white; }
        div, input, select { color-scheme: dark; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ============================================
# PAGE 1 — PREDICTION UI
# ============================================
if page == "Prediction":
    st.title("🏥 High-Risk Customer Classifier")
    st.write("Use the inputs below to predict customer high-risk status.")

    # --------------------------------------
    # DEMOGRAPHICS
    # --------------------------------------
    st.subheader("👤 Demographics")
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 100, 40, help="Patient's age in years.")
        sex = st.selectbox("Sex", ["Female", "Male", "Other", "Unknown"])
        household_size = st.slider("Household Size", 1, 10, 3)
        dependents = st.slider("Dependents", 0, 5, 1)

    with col2:
        region = st.selectbox("Region", ["North", "Central", "South", "West", "East"])
        urban_rural = st.selectbox("Urban/Rural", ["Urban", "Suburban", "Rural"])
        income = st.number_input("Income", 0, 500000, 60000)
        marital_status = st.selectbox(
            "Marital Status", ["Single", "Married", "Divorced", "Widowed", "Unknown"]
        )

    # --------------------------------------
    # SOCIO-ECONOMIC
    # --------------------------------------
    st.subheader("🎓 Socio-Economic Information")
    col3, col4 = st.columns(2)

    with col3:
        education = st.selectbox(
            "Education Level",
            ["No HS", "HS", "Some College", "Bachelors", "Masters", "Doctorate"],
        )

    with col4:
        employment_status = st.selectbox(
            "Employment Status",
            ["Employed", "Self-employed", "Retired", "Unemployed", "Unknown"],
        )

    # --------------------------------------
    # LIFESTYLE
    # --------------------------------------
    st.subheader("💡 Lifestyle")
    col5, col6 = st.columns(2)

    with col5:
        bmi = st.slider("BMI", 10.0, 60.0, 25.0, help="Body Mass Index.")
        alcohol_freq = st.selectbox(
            "Alcohol Frequency", ["Weekly", "Daily", "Occasional", "Unknown"]
        )

    with col6:
        smoker = st.selectbox("Smoking Status", ["Never", "Former", "Current"])

    # --------------------------------------
    # MEDICAL HISTORY
    # --------------------------------------
    st.subheader("🏥 Medical Conditions")
    col7, col8 = st.columns(2)

    with col7:
        hypertension = int(st.toggle("Hypertension", help="High blood pressure."))
        diabetes = int(st.toggle("Diabetes", help="Diagnosed diabetes."))
        asthma = int(st.toggle("Asthma"))
        copd = int(st.toggle("COPD"))

    with col8:
        cardio = int(st.toggle("Cardiovascular Disease"))
        cancer = int(st.toggle("Cancer History"))
        kidney = int(st.toggle("Kidney Disease"))
        liver = int(st.toggle("Liver Disease"))

    col9, col10 = st.columns(2)

    with col9:
        arthritis = int(st.toggle("Arthritis"))
        mental = int(st.toggle("Mental Health Condition"))

    with col10:
        chronic_count = st.slider("Chronic Disease Count", 0, 10, 1)

    # --------------------------------------
    # HEALTHCARE UTILIZATION
    # --------------------------------------
    st.subheader("⚕️ Healthcare Utilization")
    col11, col12 = st.columns(2)

    with col11:
        visits = st.slider("Visits Last Year", 0, 50, 2)
        hospitalizations = st.slider("Hospitalizations (3 yrs)", 0, 10, 0)
        proc_img = st.slider("Imaging Procedures", 0, 20, 0)

    with col12:
        days_hosp = st.slider("Days Hospitalized (3 yrs)", 0, 200, 0)
        med_count = st.slider("Medication Count", 0, 30, 1)
        proc_surg = st.slider("Surgery Procedures", 0, 10, 0)

    col13, col14 = st.columns(2)

    with col13:
        proc_physio = st.slider("Physio Procedures", 0, 30, 0)
        proc_consult = st.slider("Consultation Procedures", 0, 30, 0)

    with col14:
        proc_lab = st.slider("Lab Procedures", 0, 40, 0)

    # --------------------------------------
    # LAB VALUES
    # --------------------------------------
    st.subheader("🧪 Lab & Vital Signs")
    col15, col16 = st.columns(2)

    with col15:
        systolic_bp = st.slider("Systolic BP", 80, 200, 120)
        ldl = st.slider("LDL Cholesterol", 50, 250, 120)

    with col16:
        diastolic_bp = st.slider("Diastolic BP", 50, 120, 80)
        hba1c = st.slider("HbA1c", 3.0, 12.0, 5.5)

    # --------------------------------------
    # POLICY INFORMATION
    # --------------------------------------
    st.subheader("📄 Insurance Policy")
    plan_type = st.selectbox("Plan Type", ["HMO", "PPO", "POS", "EPO"])
    network = st.selectbox("Network Tier", ["Bronze", "Silver", "Gold", "Platinum"])
    deductible = st.number_input("Deductible", 0, 5000, 500)
    copay = st.number_input("Copay", 0, 100, 20)
    provider_quality = st.slider("Provider Quality Score", 1.0, 5.0, 3.0)
    policy_changes = st.slider("Policy Changes (2 yrs)", 0, 5, 0)

    # ============================================
    # BUILD INPUT ROW FOR MODEL
    # ============================================
    input_row: Dict[str, Any] = {col: 0 for col in expected_columns}

    input_row.update(
        {
            "age": age,
            "sex": sex,
            "region": region,
            "urban_rural": urban_rural,
            "income": income,
            "education": education,
            "marital_status": marital_status,
            "employment_status": employment_status,
            "household_size": household_size,
            "dependents": dependents,
            "bmi": bmi,
            "smoker": smoker,
            "alcohol_freq": alcohol_freq,
            "hypertension": hypertension,
            "diabetes": diabetes,
            "asthma": asthma,
            "copd": copd,
            "cardiovascular_disease": cardio,
            "cancer_history": cancer,
            "kidney_disease": kidney,
            "liver_disease": liver,
            "arthritis": arthritis,
            "mental_health": mental,
            "chronic_count": chronic_count,
            "visits_last_year": visits,
            "hospitalizations_last_3yrs": hospitalizations,
            "days_hospitalized_last_3yrs": days_hosp,
            "medication_count": med_count,
            "proc_imaging_count": proc_img,
            "proc_surgery_count": proc_surg,
            "proc_physio_count": proc_physio,
            "proc_consult_count": proc_consult,
            "proc_lab_count": proc_lab,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "ldl": ldl,
            "hba1c": hba1c,
            "plan_type": plan_type,
            "network_tier": network,
            "deductible": deductible,
            "copay": copay,
            "provider_quality": provider_quality,
            "policy_changes_last_2yrs": policy_changes,
        }
    )

    input_df = pd.DataFrame([input_row])

    # ============================================
    # RUN PREDICTION
    # ============================================
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error(f"🔴 High-Risk Customer\nProbability: {probability:.2f}")
    else:
        st.success(f"🟢 Low-Risk Customer\nProbability: {probability:.2f}")

    # ============================================
    # RISK EXPLANATION ENGINE
    # ============================================
    st.subheader("🧠 Why This Prediction?")

    logit = model.named_steps["logit"]
    pre = model.named_steps["preprocess"]

    feature_names = pre.get_feature_names_out()
    coeffs = logit.coef_[0]
    transformed = pre.transform(input_df)[0]
    contrib = coeffs * transformed

    top_idx = np.argsort(np.abs(contrib))[::-1][:5]

    explanations = []
    for idx in top_idx:
        fname = feature_names[idx].replace("cat__", "").replace("num__", "")
        value = contrib[idx]
        if value > 0:
            explanations.append(f"- **{fname}** increased your risk.")
        else:
            explanations.append(f"- **{fname}** helped reduce your risk.")

    for line in explanations:
        st.write(line)

    # Save for report
    st.session_state["last_prediction"] = prediction
    st.session_state["last_probability"] = probability
    st.session_state["last_explanation"] = "\n".join(explanations)
    st.session_state["last_input"] = input_df

# ============================================
# PAGE 2 — MODEL INFO
# ============================================
elif page == "Model Info":
    st.title("📘 Model Information")
    st.write("""
    This app uses a Logistic Regression model built with:
    - One-Hot Encoding (Categorical)
    - Standard Scaling (Numeric)
    - LASSO Variant for Feature Selection
    - SGD Variant (Gradient Descent)

    The model achieved:
    - **Accuracy ≈ 97%**
    - **Recall ≈ 96%**
    - **AUC ≈ 0.998**
    """)

# ============================================
# PAGE 3 — DOWNLOAD REPORT
# ============================================
elif page == "Download Report":
    st.title("📄 Download Prediction Report")

    if "last_prediction" not in st.session_state:
        st.warning("Please run a prediction first from the Prediction tab.")
    else:
        pred = st.session_state["last_prediction"]
        prob = st.session_state["last_probability"]
        explanation = st.session_state["last_explanation"]
        user_input_df = st.session_state["last_input"]

        report = f"""
        High-Risk Prediction Report
        ---------------------------
        Prediction: {"High Risk" if pred == 1 else "Low Risk"}
        Probability: {prob:.4f}

        Explanation:
        {explanation}
        """

        st.download_button(
            label="📥 Download Report (TXT)",
            data=report,
            file_name="risk_report.txt",
            mime="text/plain",
        )

        st.download_button(
            label="📥 Download Input Data (CSV)",
            data=user_input_df.to_csv().encode(),
            file_name="input_data.csv",
            mime="text/csv",
        )
