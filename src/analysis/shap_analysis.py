from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from scipy.sparse import issparse
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_clean.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "logistic_regression_pipeline.joblib"

OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "shap_summary.png"


def load_data():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn", "customerID"], errors="ignore")

    y = df["Churn"].map({"No": 0, "Yes": 1})

    return X, y


def explain_model():

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Load trained model
    pipeline = joblib.load(MODEL_PATH)

    preprocessor = pipeline.named_steps["preprocessor"]

    classifier = pipeline.named_steps["classifier"]

    # Transform data
    X_train_transformed = preprocessor.transform(X_train)

    X_test_transformed = preprocessor.transform(X_test)

    # Convert sparse matrix to dense if required
    if issparse(X_train_transformed):
        X_train_transformed = X_train_transformed.toarray()

    if issparse(X_test_transformed):
        X_test_transformed = X_test_transformed.toarray()

    # Select background and explanation samples
    background = X_train_transformed[:100]

    X_explain = X_test_transformed[:200]

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # SHAP explanation
    explainer = shap.LinearExplainer(
        classifier,
        background
    )

    shap_values = explainer(X_explain)

    # SHAP summary plot
    shap.summary_plot(
        shap_values.values,
        X_explain,
        feature_names=feature_names,
        show=False
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        OUTPUT_PATH,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print("SHAP analysis completed successfully!")

    print("SHAP plot saved at:", OUTPUT_PATH)


if __name__ == "__main__":

    explain_model()