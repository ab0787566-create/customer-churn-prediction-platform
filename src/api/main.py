from pathlib import Path

import joblib
import pandas as pd
import os
import psycopg2

from psycopg2.extras import Json
from dotenv import load_dotenv
from fastapi import HTTPException

from fastapi import FastAPI
from pydantic import BaseModel


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "logistic_regression_pipeline.joblib"
)
# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# Load trained model
model = joblib.load(MODEL_PATH)

def get_db_connection():

    connection = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        sslmode="require"
    )

    return connection

# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0"
)


# Customer input structure
class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# Home route
@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Prediction route
@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame(
        [customer.dict()]
    )

    prediction = model.predict(customer_data)[0]

    probability = model.predict_proba(customer_data)[0][1]

    result = "Churn" if prediction == 1 else "Not Churn"

    # Save prediction in PostgreSQL
    try:

        connection = get_db_connection()

        try:
            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    INSERT INTO prediction_logs
                    (customer_data, prediction, churn_probability)
                    VALUES (%s, %s, %s)
                    """,
                    (
                        Json(customer.dict()),
                        result,
                        float(probability)
                    )
                )

            connection.commit()

        finally:
            connection.close()

    except Exception as error:

        print("Database error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be saved in database."
        )

    return {
        "prediction": result,
        "churn_probability": round(float(probability), 4),
        "database_status": "Prediction saved successfully"
    }