import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📞", layout="centered")
st.title("📞 Telco Customer Churn Predictor")
st.write("Fill in the customer details and click Predict.")

GENDER = ["Female", "Male"]
YES_NO = ["No", "Yes"]
PARTNER = ["No", "Yes"]
DEPENDENTS = ["No", "Yes"]
MULTIPLE_LINES = ["No", "No phone service", "Yes"]
INTERNET = ["DSL", "Fiber optic", "No"]
SERVICE_OPTS = ["No", "No internet service", "Yes"]
CONTRACT = ["Month-to-month", "One year", "Two year"]
PAPERLESS = ["No", "Yes"]
PAYMENT = [
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]

with st.form("customer_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", GENDER)
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", PARTNER)
        dependents = st.selectbox("Dependents", DEPENDENTS)
        tenure = st.number_input("Tenure (months)", min_value=0, value=12, step=1)
        phone = st.selectbox("Phone Service", YES_NO)
        multiple = st.selectbox("Multiple Lines", MULTIPLE_LINES)
        internet = st.selectbox("Internet Service", INTERNET)
        security = st.selectbox("Online Security", SERVICE_OPTS)
    with col2:
        backup = st.selectbox("Online Backup", SERVICE_OPTS)
        protection = st.selectbox("Device Protection", SERVICE_OPTS)
        tech = st.selectbox("Tech Support", SERVICE_OPTS)
        tv = st.selectbox("Streaming TV", SERVICE_OPTS)
        movies = st.selectbox("Streaming Movies", SERVICE_OPTS)
        contract = st.selectbox("Contract", CONTRACT)
        paperless = st.selectbox("Paperless Billing", PAPERLESS)
        payment = st.selectbox("Payment Method", PAYMENT)
        monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.35, step=0.01)
        total = st.number_input("Total Charges", min_value=0.0, value=844.2, step=0.01)

    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
    else:
        if resp.status_code == 200:
            result = resp.json()
            st.success(f"Churn prediction: {result['churn_label']}")
            st.metric("Churn probability", f"{result['churn_probability']:.2%}")
            st.write(f"Risk level: **{result['risk_level']}**")
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")
