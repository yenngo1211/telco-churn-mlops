import os
import streamlit as st
import requests

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8001/predict"
)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write("Enter customer information to predict churn risk.")

YES_NO = ["Yes", "No"]
INTERNET_OPTIONS = ["Yes", "No", "No internet service"]

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Information")

        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", YES_NO)
        dependents = st.selectbox("Dependents", YES_NO)

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            value=12
        )

        phone = st.selectbox("Phone Service", YES_NO)

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    with col2:
        st.subheader("Internet Services")

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox("Online Security", INTERNET_OPTIONS)
        backup = st.selectbox("Online Backup", INTERNET_OPTIONS)
        protection = st.selectbox("Device Protection", INTERNET_OPTIONS)
        support = st.selectbox("Tech Support", INTERNET_OPTIONS)
        streaming_tv = st.selectbox("Streaming TV", INTERNET_OPTIONS)
        streaming_movies = st.selectbox("Streaming Movies", INTERNET_OPTIONS)

    with col3:
        st.subheader("Billing Information")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox("Paperless Billing", YES_NO)

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )

if submitted:

    payload = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines if phone == "Yes" else "No phone service",
        "InternetService": internet,
        "OnlineSecurity": security if internet != "No" else "No internet service",
        "OnlineBackup": backup if internet != "No" else "No internet service",
        "DeviceProtection": protection if internet != "No" else "No internet service",
        "TechSupport": support if internet != "No" else "No internet service",
        "StreamingTV": streaming_tv if internet != "No" else "No internet service",
        "StreamingMovies": streaming_movies if internet != "No" else "No internet service",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    try:
        with st.spinner("Predicting..."):

            response = requests.post(
                API_URL,
                json=payload,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

        probability = result["churn_probability"]
        prediction = result["churn_prediction"]

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.error("High Churn Risk")
        else:
            st.success("Low Churn Risk")

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")