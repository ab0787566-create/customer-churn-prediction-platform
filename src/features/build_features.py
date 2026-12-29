from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (PROJECT_ROOT/"data"/"processed"/"telco_churn_clean.csv")

def load_data():
    """Load the cleaned customer churn dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"cleaned dataset not found:{DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' is missing.")

    return df

def prepare_features(df):
    """Separate input features from the target."""
    df = df.copy()

    # customer ID identifies a customer but is not
    # a useful direct predictive feature.
    X = df.drop(columns=["Churn", "customerID"], errors = "ignore")

    # convert target labels into binary values.
    y = df["Churn"].map({"No":0, "Yes":1})
   
    if y.isnull().any():
     raise ValueError("Unexpected values found in the churn column.")

    return X, y.astype(int)


def build_preprocessor(X):
   """"Build preprocessing pipelines for numeric and categorical data."""

   numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

   categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

   numerical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),
                                        ("scaler", StandardScaler()),])

   categorical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"),),
                                          ("encoder", OneHotEncoder(handle_unknown="ignore"),),])

   preprocessor = ColumnTransformer(transformers=[("num", numerical_pipeline, numerical_features),
                                                  ("cat", categorical_pipeline, categorical_features),])

   return preprocessor

if __name__ == "__main__":
   df = load_data()
   X, y = prepare_features(df)
   preprocessor = build_preprocessor(X)

   print("Dataset shape:", df.shape)
   print("Input features shape:", X.shape)
   print("Target shape:", y.shape)
   print("\nTarget distribution:")

   print(y.value_counts().rename(index ={0: "No", 1: "Yes"}))
   print("\nNumerical features:", X.select_dtypes(include=["int64", "float64"]).columns.to_list())
   print("\nCategorical features count:",len(X.select_dtypes(include=["object", "category", "bool"]).columns))
   print("\nPreprocessing pipeline created successfully.")   