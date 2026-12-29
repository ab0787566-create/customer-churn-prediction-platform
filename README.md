# Customer Churn Prediction & Retention Intelligence Platform

## Project Overview

The Customer Churn Prediction & Retention Intelligence Platform is an end-to-end Machine Learning project designed to predict customer churn and help businesses understand customer retention.

The project uses customer data to predict whether a customer is likely to leave a service and provides churn probability through a prediction API and interactive dashboard.

## Objectives

- Predict customer churn using Machine Learning.
- Analyze customer behavior and churn patterns.
- Identify important factors influencing customer churn.
- Provide real-time predictions through FastAPI.
- Store prediction history in PostgreSQL.
- Monitor prediction statistics through a dashboard.

## Technologies Used

- **Programming:** Python, SQL
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Explainability:** SHAP
- **Experiment Tracking:** MLflow
- **API Development:** FastAPI
- **Database:** PostgreSQL
- **Dashboard:** Streamlit
- **Testing:** Pytest
- **CI:** GitHub Actions

## Machine Learning Model

Multiple classification models were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Logistic Regression was selected as the final model based on its churn recall performance.

### Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 73.81% |
| Precision | 50.43% |
| Recall | 78.34% |
| F1 Score | 61.36% |
| ROC-AUC | 84.17% |

## Project Features

1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Machine Learning Model Training
5. Model Evaluation
6. SHAP Explainability
7. MLflow Experiment Tracking
8. FastAPI Prediction Endpoint
9. PostgreSQL Prediction Logging
10. Streamlit Interactive Dashboard
11. Model Monitoring
12. Automated Testing with Pytest
13. GitHub Actions CI

## Project Structure

```text
customer-churn-platform/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│
├── src/
│   ├── analysis/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── api/
│   ├── dashboard/
│   └── monitoring/
│
├── tests/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ab0787566-create/customer-churn-prediction-platform.git
```

### 2. Open Project Folder

```bash
cd customer-churn-prediction-platform
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and configure your PostgreSQL credentials:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=customer_churn_db
DB_USER=your_username
DB_PASSWORD=your_password
```

Do not upload your `.env` file or database password to GitHub.

## Run the Application

### Start FastAPI

```bash
uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit Dashboard

Open another terminal and run:

```bash
python -m streamlit run src/dashboard/app.py
```

## Run Tests

```bash
python -m pytest -v
```

## Model Monitoring

The project includes a monitoring module that retrieves prediction statistics from PostgreSQL, including:

- Total predictions
- Churn predictions
- Not churn predictions
- Average churn probability

## Future Scope

- Cloud deployment of the API and dashboard.
- Further improvements in model performance.
- Additional monitoring and evaluation.

## Author

**Aditya Bhardwaj**

GitHub: https://github.com/ab0787566-create
