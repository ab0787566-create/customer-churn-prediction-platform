import pandas as pd

# dataset path
file_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

#load the CSV file
df = pd.read_csv(file_path)

# check dataset information
print("dataset loaded successfully")
print("dataset shape:", df.shape)

print("\nfirst 5 rows:")
print(df.head())

print("\ncolumns names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset info:")
print(df.info())

print("\nStatistical summary:")
print(df.describe(include='all'))

print("\nChurn count:")
print(df['Churn'].value_counts())

print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True)*100)

#step 2: data cleaning checks
print("\nTotalCharges Data Types:")
print(df['TotalCharges'].dtype)

print("\nBlank TotalCharges values:")
print((df["TotalCharges"].astype(str).str.strip() == "").sum())

print("\nMissing values before cleaning:")
print(df.isnull().sum().sum())

#check blank values in totalcharges
print("\nBlank TotalCharges rows:")

blank_rows = df[df["TotalCharges"].astype(str).str.strip() == ""]

print(blank_rows[["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])

print("\nBlank TotalCharges before cleaning:")
print((df["TotalCharges"].astype(str).str.strip() == "").sum())

# convert TotalCharges to numeric, coerce errors to NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')

#check missing values after cleaning
print("\nMissing values after conversion:")
print(df.isnull().sum())

# check rows where total charges is missing
print("\nRows with missing TotalCharges:")
print(df[df["TotalCharges"].isnull()])

#check missing values in total charges
print("\nMissing TotalCharges rows:")
print(df[df["TotalCharges"].isnull()][["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])
print("\nDataset shape after conversion:")
print(df.shape) 

# check all rows with missing totalcharges
missing_rows = df[df["TotalCharges"].isnull()]
print("\nTotal missing TotalCharges rows:")
print(len(missing_rows))

print("\nTenure values for missing rows:")
print(missing_rows["tenure"].value_counts())

print("\nChurn values for missing rows:")
print(missing_rows["Churn"].value_counts())


# convert TotalCharges to numeric values
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')

#filling missing values in TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

#check missing values after filling
print("\nMissing values after filling TotalCharges:")
print(df.isnull().sum())

#check total charges datatype
print("\nTotalCharges Data Types after filling:")
print(df['TotalCharges'].dtype)