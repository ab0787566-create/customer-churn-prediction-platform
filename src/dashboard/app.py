from pathlib import Path
import os

import streamlit as st
import requests
import psycopg2
import pandas as pd

from dotenv import load_dotenv


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

API_URL = os.getenv(
    "API_URL",
    "https://customer-churn-prediction-platform-jawt.onrender.com/predict"
)


# Database connection
def get_db_connection():

    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )


# Dashboard configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


st.title("Customer Churn Prediction Platform")

st.write(
    "Predict customer churn using Machine Learning."
)


# Customer input form
st.header("Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox("Gender", ["Male", "Female"])

        senior = st.selectbox("Senior Citizen", [0, 1])

        partner = st.selectbox("Partner", ["Yes", "No"])

        dependents = st.selectbox("Dependents", ["Yes", "No"])

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone = st.selectbox("Phone Service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=55.5
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=666.0
        )

    submit = st.form_submit_button("Predict Churn")


# Prediction
if submit:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:

        response = requests.post(
            API_URL,
            json=customer_data,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        st.subheader("Prediction Result")

        if result["prediction"] == "Churn":
            st.error("Customer is likely to Churn")
        else:
            st.success("Customer is likely to Not Churn")

        st.metric(
            "Churn Probability",
            f"{result['churn_probability'] * 100:.2f}%"
        )

        st.success(result["database_status"])

    except requests.exceptions.RequestException as error:

        st.error(f"API connection error: {error}")


# Prediction history
st.header("Prediction History")

if st.button("Refresh Prediction History"):

    try:

        connection = get_db_connection()

        query = """
            SELECT
                id,
                prediction,
                churn_probability,
                created_at
            FROM prediction_logs
            ORDER BY created_at DESC
        """

        history = pd.read_sql_query(query, connection)

        connection.close()

        st.dataframe(
            history,
            use_container_width=True
        )

    except Exception as error:

        st.error(f"Database error: {error}")

# Model Monitoring
st.header("Model Monitoring")

if st.button("Refresh Model Monitoring"):

    try:

        connection = get_db_connection()

        query = """
            SELECT
                COUNT(*) AS total_predictions,

                COUNT(*) FILTER (
                    WHERE LOWER(TRIM(prediction)) = 'churn'
                ) AS churn_predictions,

                COUNT(*) FILTER (
                    WHERE LOWER(TRIM(prediction)) = 'not churn'
                ) AS not_churn_predictions,

                AVG(churn_probability) AS average_probability

            FROM prediction_logs;
        """

        cursor = connection.cursor()

        cursor.execute(query)

        result = cursor.fetchone()

        cursor.close()
        connection.close()

        total = result[0]
        churn = result[1]
        not_churn = result[2]
        avg_probability = result[3] or 0

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Predictions", total)

        with col2:
            st.metric("Churn Predictions", churn)

        with col3:
            st.metric("Not Churn Predictions", not_churn)

        with col4:
            st.metric(
                "Average Churn Probability",
                f"{avg_probability * 100:.2f}%"
            )

        if total == 0:
            st.warning("No prediction data available.")

        else:
            st.success("Model Monitoring Data Loaded Successfully")

    except Exception as error:

        st.error(f"Monitoring Error: {error}")        