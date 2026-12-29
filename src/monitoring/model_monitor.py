import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def get_monitoring_report():

    connection = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            COUNT(*) AS total_predictions,
            COUNT(*) FILTER (
                WHERE prediction = 'Churn'
            ) AS churn_predictions,
            COUNT(*) FILTER (
                WHERE LOWER(TRIM(prediction)) = 'not churn'
            ) AS not_churn_predictions,
            AVG(churn_probability) AS average_probability
        FROM prediction_logs;
    """)

    result = cursor.fetchone()

    cursor.close()
    connection.close()

    return {
        "total_predictions": result[0],
        "churn_predictions": result[1],
        "not_churn_predictions": result[2],
        "average_churn_probability": round(result[3], 4)
        if result[3] is not None else 0
    }

if __name__ == "__main__":
    report = get_monitoring_report()

    print("\nMODEL MONITORING REPORT")
    print("----------------------")

    for key, value in report.items():
        print(f"{key}: {value}")