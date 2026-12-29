import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# load the dataset
file_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

# 2. clean totalcharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 3. dataset overview
print("=" * 50)
print("CUSTOMER CHURN DATASET OVERVIEW")
print("=" * 50)

print("\nDataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumns information:")
print(df.info())

# 4. check for duplicate rows
print("\nDuplicate rows:", df.duplicated().sum())

# 5. check count and percentage
churn_counts = df['Churn'].value_counts()
churn_percentages = (df['Churn'].value_counts(normalize=True) * 100)

print("\nChurn counts:")
print(churn_counts)
print("\nChurn percentages:")
print(churn_percentages.round(2))

# 6. plot churn distribution
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
ax = sns.countplot(data = df, x="Churn", hue="Churn", order=["No", "Yes"], palette="Set2", legend=False)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (Yes = Customer Left)")
plt.ylabel("Number of Customers")

# display counts on top of bars
for bar in ax.patches:
    height = bar.get_height()
    ax.annotate(f"{int(height):,}", (bar.get_x() + bar.get_width() / 2, height),
                 ha="center", va="bottom")

plt.tight_layout()
plt.show()   

# 7. analyze churn by contract type
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Contract", hue="Churn", 
              order=["Month-to-month", "One year", "Two year"], palette="Set2")

plt.title("Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")
plt.tight_layout()
plt.show()

# 8. calculate churn rate by contract type
contract_churn_rate = (df.groupby("Contract", observed=True)
                       ["Churn"].apply(lambda x: (x == "Yes").mean() * 100).sort_values(ascending=False))
print("\nContract Churn Rates:")
print(contract_churn_rate.round(2))

#plot churn rate
plt.figure(figsize=(9, 5))
ax = sns.barplot(x=contract_churn_rate.index, y=contract_churn_rate.values, 
                 hue=contract_churn_rate.index, palette="Set2", legend=False)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")

for bar in ax.patches:
    height = bar.get_height()
    ax.annotate(f"{height:.1f}%", (bar.get_x() + bar.get_width() / 2, height),
                 ha="center", va="bottom")
    
plt.tight_layout()
plt.show()

# 9. analyze churn by customer tenure
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="layer", 
             bins=30, element="step", stat="count")

plt.title(" CustomerChurn Distribution by Tenure")
plt.xlabel("Tenure (months)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# 10. analyze monthly charges by churn 
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette="Set2", legend=False)
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn (Yes = Customer Left)")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.show()

# 5. Churn rate by Monthly Charges group
# create a copy of dataset
charges_df = df.copy()

# create monthly charges groups
charges_df["ChargesGroup"] = pd.cut(charges_df["MonthlyCharges"], bins=[0, 30, 60, 90, 120], 
                        labels=["Low(0-30)", "Medium(30-60)", "High(60-90)", "Very High(90-120)"],
                                    include_lowest=True)

# calculate churn rate for each group
charges_churn_rate = (charges_df.groupby("ChargesGroup", observed=False)
                      ["Churn"].apply(lambda x: (x == "Yes").mean() * 100))

print("\nchurn rate by Monthly Charges group(%):")
print(charges_churn_rate.round(2))

#plot the results
plt.figure(figsize=(10, 6))
bars = plt.bar(charges_churn_rate.index.astype(str), charges_churn_rate.values)
plt.title("Churn Rate by Monthly Charges Group")
plt.xlabel("Monthly Charges Group")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.4)

# add percentage labels 
for bar in bars:
    height = bar.get_height()
    plt.annotate(f"{height:.1f}%", (bar.get_x() + bar.get_width() / 2, height),
                 ha="center", va="bottom")

plt.tight_layout()
plt.show()

# final EDA summary
print("\n=====Final EDA Summary=====")

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTotalCharges Data Types:")
print(df['TotalCharges'].dtype)

print("\nCustomer Churn Percentage:")
print((df["Churn"].value_counts(normalize=True)*100).round(2))

print("\nNumerical columns summary:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())