from pathlib import Path

import pandas as pd
import joblib
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_churn_clean.csv"
)
MODEL_PATH = PROJECT_ROOT / "artifacts" / "logistic_regression_pipeline.joblib"

def load_data():
    """Load the cleaned dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


def prepare_data(df):
    """Separate input features and target."""
    df = df.copy()

    if "Churn" not in df.columns:
        raise ValueError("Churn column is missing.")

    X = df.drop(
        columns=["Churn", "customerID"],
        errors="ignore",
    )

    y = df["Churn"].map({"No": 0, "Yes": 1})

    if y.isnull().any():
        raise ValueError("Unexpected values in Churn.")

    return X, y.astype(int)


def build_model_pipeline(X, model):
    """Preprocess data and train the selected model."""
    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def evaluate_model(name, model, X_test, y_test):
    """Evaluate a trained classification model."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")

    print(f"Recall:  {recall_score(y_test, predictions, zero_division=0):.4f}")
    
    print(f"F1 Score:  {f1_score(y_test, predictions, zero_division=0):.4f}")

    print(f"ROC-AUC:   {roc_auc_score(y_test, probabilities):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["No Churn", "Churn"], zero_division=0,))


def main():
    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            solver="liblinear",
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Original input features:", X.shape[1])

    mlflow.set_experiment("Customer Churn Prediction")

    trained_pipelines = {}

    for name, model in models.items():

        with mlflow.start_run(run_name=name):

            pipeline = build_model_pipeline(X_train, model)

            pipeline.fit(X_train, y_train)

            trained_pipelines[name] = pipeline

        # Predictions
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

        # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_prob)

        # Log model parameters
            params = {
                key: value
                for key, value in model.get_params().items()
                if isinstance(value, (str, int, float, bool))
            }

            mlflow.log_params(params)

        # Log evaluation metrics
            mlflow.log_metrics({
                "accuracy": accuracy,
               "precision": precision,
               "recall": recall,
               "f1_score": f1,
               "roc_auc": roc_auc
           })

            print(f"\n{name} experiment logged successfully!")

            evaluate_model(name, pipeline, X_test, y_test)


# Save selected Logistic Regression model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        trained_pipelines["Logistic Regression"],
        MODEL_PATH
   )

    print("\nSelected model saved successfully!")
    print("Model location:", MODEL_PATH)


if __name__ == "__main__":
    main()