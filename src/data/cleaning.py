import pandas as pd
from pathlib import Path

# project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# file paths
RAW_FILE = (PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "telco_churn_clean.csv"

def load_data(file_path):
    """Load the original customer dataset."""

    df = pd.read_csv(file_path)
    
    # remove extra spaces in column names
    df.columns = df.columns.str.strip()

    return df

def clean_data(df):
    """Clean data types and handle invalid values."""
    df = df.copy()

    #remove duplicate rows
    df = df.drop_duplicates()
    
    # convert TotalCharges to numeric. blank strings became NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
    
    # report missing values before handling them
    print("\nMissing values before handling:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # in this datset, blank TotalCharges usually correspond
    # to customers with tenure = 0.
    # verify this before filling missing values.
    missing_mask = df["TotalCharges"].isnull()
    print("\nRows with missing TotalCharges:")
    print(df.loc[missing_mask, ["tenure", "MonthlyCharges", "Churn"]])

    # totalcharges is cumulative. for new customers with 
    #tenure = 0, a total charge of 0 is a reasonable
    #dataset-specific treatment, provided the rows are verified.

    valid_zero_tenure = missing_mask & (df["tenure"] ==0)
    df.loc[valid_zero_tenure, "TotalCharges"] = 0

    # do not silently fill any unexpected missing values.
    remaining_missing = df.isnull().sum()
    if remaining_missing.any():
        print("\nRemaining missing values:")

        print(remaining_missing[remaining_missing > 0]) 
        raise ValueError("unexpected miising values remain. review them before proceeding.")

    return df

def save_data(df, file_path):
    """Save cleaned data to the processed folder."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"\nCleaned data saved to:{file_path}")

def main():
    df = load_data(RAW_FILE)
    print("Original dataset shape:", df.shape)
    cleaned_df = clean_data(df)
    print("\nCleaned dataset shape:", cleaned_df.shape)
    print("Duplicate rows remaining:", cleaned_df.duplicated().sum())
    print("Missing values remaining:", cleaned_df.isnull().sum().sum())

    save_data(cleaned_df, CLEAN_FILE)

if __name__ == "__main__":
    main()        
    

